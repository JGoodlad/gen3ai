# TRAINING RUN — STANDARD OPERATING PROCEDURE

**This is the standard location for operational procedure (SOP) documents: `designs/ops/`.** This
file is the procedure for launching, watching, killing, relaunching and reading a training run.
It is always-current (same contract as `designs/ARCHITECTURE.md`): state what is true now, no
narrative; the WHY behind a rule is one sentence plus a pointer to the ledger entry that taught it.
Per-era launch commands live in that era's runbook (`designs/ai_v12/launch_runbook.md` today); the
end-of-run batteries live in `designs/research_state/gen*_endofrun_runbook.md`. This document is
era-independent.

Owner rulings are marked **(owner, date)**. Everything else is a standing rule the team adopted.
This file and [`ORCHESTRATOR_SOP.md`](ORCHESTRATOR_SOP.md) are the PROCEDURES OF RECORD; the
project-memory files that used to hold these rules are pointers to them.

---

## 0. Roles, and how sessions find each other

| role | who | does |
|---|---|---|
| **Owner** | the human | the only source of approval; decides kills that are not pre-registered, retention applies, baseline changes |
| **Orchestrator** | one Claude session, renamed per handoff | dispatches agents, LANDS branches, banks ledger entries, keeps `UNDERSTANDING.md` current, relays to peers |
| **Training Run** | one Claude session | RUNS the arm: launch, watchers, crons, kill/relaunch, routine ledger entries for incidents on its run; messages the orchestrator on belief change, blocked, gate failure, batch complete |
| **Agents** | subagents in isolated worktrees | build and measure; never write under `models/`, never launch, never touch the Showdown servers on :8000/:8001 |

**The Training Run session reports to the ORCHESTRATOR, not to the owner.** The orchestrator is its
scrum master (`ORCHESTRATOR_SOP.md` §1): it holds the backlog, unblocks it, and carries owner-facing
traffic. Anything needing the owner's approval is escalated through the orchestrator, never decided
here.

**Standing autonomy grant (owner, 2026-09-03** — *"you can give it more autonomy if needed so it
doesn't wake you unnecessarily"***).** This session may, without asking:

- commit and LAND its own measurement artifacts;
- bank ROUTINE ledger entries — launches, pin and pool checks, calibration passes, housekeeping;
- make small, already-justified instrument fixes.

It messages the orchestrator only for: a belief-changing reading, a blocker or an owner-go item, a
meter-gate failure or a crash, and the completion of a batch. **Tiebreak: message if the ledger's
headline entries would read differently because of it.** Its silence is expected, not a stall.

**Who is the orchestrator right now** is written to one file that every session on this box can
read at any time, because session names change on every handoff and `ListAgents` shows a dozen
similar rows:

```
~/.claude/projects/-home-goodlad-dev-gen3ai/ORCHESTRATOR
```

One line: `<session name> [<ref>] · session <id> · since <ISO timestamp> · <one-line scope>`. The
orchestrator writes it when it takes a handoff and again if its name changes; a session that needs
the orchestrator does `cat` on it, then confirms the name is listed as live by `ListAgents` before
sending. A stale file (name not live) means "no orchestrator; hold routine traffic, push-notify the
owner on anything blocking". Peer sessions cannot grant owner approval — relay, never escalate.

**Alerting reaches the owner through Remote Control only** (owner, 2026-09-06): there is no
session-independent channel, so when every session is down nothing can page them. The layer-1 OS
watcher's status file is therefore the record of the unattended period, and any session taking over
a run reads it before anything else. The orchestrator carries no cap on unasked GPU commitments and
decides the next arm from the data (`ORCHESTRATOR_SOP.md` §6).

**If this session dispatches a subagent**, the dispatch rules are the orchestrator's and are not
duplicated here: Opus only, never a fork, `isolation: "worktree"`, no conditional git-state
instructions in the brief, hazards in the report are findings — `ORCHESTRATOR_SOP.md` §2. The stall
mechanics (`stallMs`, the two watchdogs, resume-then-stop) and the waiting mechanics (the
self-matching `pgrep` trap, the `Monitor` pattern) are `ORCHESTRATOR_SOP.md` §7, and the `pgrep`
trap in particular applies directly to the watchers this session arms in §2 below.

---

**Session health first (owner, 2026-10-07):** at every session start or restart, run `cc_keepalive_patch.py self` (exit 0 = PATCHED). If it reads UNPATCHED or unknown, report it to the orchestrator at once: an unpatched session falls into long stalls after its first dropped connection, and a stalled Training session cannot watch a live run. The fix is `claude daemon stop`, then relaunch with `cc_keepalive_patch.py claude agents` (`ORCHESTRATOR_SOP.md` §7, 2026-10-07 entry).

## 1. Before launch — "it launches" and "it is the experiment" are INDEPENDENT checks

**0. The GPU LEASE (owner, 2026-10-03: nobody blocks on the GPU).** Nothing in the launcher or the trainer
takes `utils.gpu_lock` (grep, 2026-10-03: only `main.h2h` and `policy_spectrum truth` do), so a run does
not protect itself from — or queue behind — other GPU users. The Training Run session therefore holds a
LEASE for the run's lifetime, taken BEFORE the launch, exactly as any GPU-using agent does:
`scripts/ops/gpu_lease.sh acquire --owner "Training O5.5" --note "<run>" --max-hours 96 --token-file ~/.claude/jobs/gpu_lease_training.token`
(it fails AT ONCE, naming the holder, if the GPU is leased or a one-off job holds it — the orchestrator
resolves that, the training agent never polls). After the launch, attach the launcher: re-run `acquire`
with `GEN3AI_GPU_LEASE_TOKEN_FILE=<that file>` and `--watch-pid <launcher pid>` (a renewal that makes the
lease end when the launcher dies). **Renew on every 55-minute cron wake** (`acquire` with the token and
`--max-hours H` re-sets the expiry to H hours from now, `0` = none; **without `--max-hours` a renewal keeps the
lease's expiry as it is**, so attaching `--watch-pid` never turns a no-expiry lease into a 12 h one; a lapsed lease
silently frees the GPU to others) and `release` when the run
ends (§4's relaunch re-acquires first). The launcher and trainer are NOT lease-aware and are not wrapped:
the lease is what keeps every other agent (whose `gpu_lock.sh` is refused AT ONCE with exit 6) off the card.
An offline GPU meter the training session itself runs goes through `scripts/ops/gpu_lock.sh`, which passes
on the same token.

**0b. The desktop is OFF (T23, owner 2026-10-05).** `gnome-shell` held 811 MiB of the 12 GiB card (~40 % of the
N=256 headroom). A CUDA run now REFUSES to start (`FATAL_CONFIG`, no restart) while a display process holds the GPU
(`utils/desktop_gpu.py`: NVML via `nvidia-smi -q -x`, graphics AND compute clients; NVML unreadable is a refusal
too). Before the launch: `sudo systemctl stop gdm.service` (passwordless through `/etc/sudoers.d/gen3ai-gpu` once the
owner has installed it); when the run is over `sudo systemctl start gdm.service` or reboot. `--dry-run` prints the same
verdict (`desktop GPU :` line). `--allow-desktop-gpu` is the dev / short-run opt-out, recorded in `metadata.json`;
`--debug` (CPU) is exempt. ⚠️ The default target stays graphical, so a reboot brings the desktop BACK: the launcher's
next restart of a run then exits `FATAL_CONFIG` at once — stop gdm again before relaunching.

**0c. The disk must fit the run (owner class fix, 2026-10-09).** On 2026-10-09 ~07:00 the root filesystem reached
100 % (2.2 GB free) while a pinned screen chain wrote checkpoints (~3.2-4.2 GB per 15M-step run); a failed checkpoint
write would have cost a registered seed. `utils/disk_guard.py` now refuses (`FATAL_CONFIG`, no restart) a launch whose
filesystem (`run_archive_dir()`) has less free space than REQUIRED, derived from the run itself and PRINTED:
`REQUIRED = (periodic checkpoints still to write + 3 extra copies (+1 on a fork) + pool snapshots (<= 20)) x
checkpoint bytes + eval cycles x 72 MiB + the compile cache not yet on disk (2.4 GiB) + sidecar/tb/logs per million
steps) x 1.25 + a 4 GiB reserve`. Checkpoint bytes come from the run's own newest checkpoint (resume), the fork
source, or the newest same-architecture run in the archive. Worked example, a fresh 15M `--arch production` run with
62.8 MB checkpoints: 15 x 62.8 MB + 3 x 62.8 MB + 8 snapshots x 62.8 MB + 8 x 72 MiB + 2.4 GiB + 90 MiB ~ 4.6 GiB,
x 1.25 + 4 GiB = ~9.7 GiB (the real run: 4.2 GB). The LAUNCHER asks before the pin / worktree / run dir exist (so a PINNED
child, whose trainer predates the guard, is covered); the trainer asks again at its own startup; `--dry-run` prints the
same verdict (`disk space :` line with the arithmetic). In flight, at every checkpoint save the trainer reads
`shutil.disk_usage` once: free < 2 x the next save prints `[DiskGuard] LOW DISK` at every save; free < 1 x stops
cleanly (the checkpoint just written stands; exit `FATAL_DISK` 8; the launcher does NOT restart); a save that fails
with ENOSPC leaves no partial file (saves are atomic, `designs/training/checkpoint_writes.md`) and stops the same way. `--allow-low-disk` is the dev / short-run opt-out (recorded
in `metadata.json` `cli_args._disk_guard`; it also stands the in-run STOP down, the warnings stay); `--debug` is exempt
from the preflight. Before a launch: `df -h /` and `du -sh models/* | sort -h` (retention:
`designs/research_state/models_retention_policy.md`) — free the archive; never pass the flag to a registered run.

**0d. The launching checkout must carry a usable `deps/pokemon-showdown` (2026-10-10, F-GE-4 of
`measurements/gpu_checks_endstate_2026-10-09/`).** The pinned child's team validation `require`s that directory, and the
launcher's pinned worktree gets it as a LINK to the LAUNCHING checkout's submodule — so a launch from an agent worktree
whose submodule was never initialised or built linked an empty placeholder, and the run died minutes later (the model and
the inference service already up) with `Cannot find module .../deps/pokemon-showdown`; the first P attempt of the
end-state GPU check died so. The LAUNCHER now asks before the pin / worktree / run dir exist: the closed list of files
team validation reads (`utils/showdown_deps.py` `NEEDS`, traced against a real validation) must be present, and `node` on
PATH, else `FATAL_CONFIG` naming the missing files and the fix; `--dry-run` prints the same verdict (`showdown deps :`
line). Never advisory (a pinned trainer predates any check of its own) and no opt-out flag. Fix, in the launching
checkout: `git submodule update --init` (if `package.json` is missing), then `./scripts/bootstrap.sh --skip-env` (links
the main checkout's built `dist/` and `node_modules/` into a worktree; leaves the shared conda env alone).

Ledger `81016942` (2026-09-06): an arm ran ~7 GPU-hours with 31 architecture flags silently at their
OFF defaults while `checkargs`, `resolve_config` and `--dry-run` all passed. Every check below
answers one of the two questions; do both.

**Does it launch?**
1. `python -m main.checkargs --argv "<argv>"` (with `--pin-commit` it judges by that commit's parser).
2. `python -m main.launcher --dry-run <argv>` — resolves role FRESH/FORK/RESTART, run dir, pin,
   inherited-vs-argv config, without creating anything. Safe on a restart; "launch it and kill it
   after the startup lines" is NOT (it is destructive on a same-run restart).
3. A 60-second `--debug --steps 8000` CPU smoke of the actual argv (`feedback: validate by executing`).

**Is it the experiment?**
4. A FRESH argv is the production architecture surface plus the experiment's overrides — built from
   `--arch production` (the launch guard, `gen3_arch_surface_guard_v1`) or the production baseline's
   recorded `original_command` — **never from a design document's abbreviated command block**.
   Expect to strip the flag family the new critic mode SUBSUMES (`checkargs` names them).
5. Diff the RESOLVED `model_config` against `designs/production_config.json` and paste the diff into
   the launch entry. The only differing keys may be the experiment's own.
6. Baselines by NAME: `python -m main.baselines check` must pass; never hand-edit
   `designs/baselines.json` or `designs/production_config.json`. **The launch entry states what this
   arm is measured AGAINST by registry name, and states every MODE flag's value as READ from the
   resolved config** (shaping vs read-only vs detached per head, each coefficient) — "what is the
   baseline?" is answered in writing at launch, never reconstructed later (owner, 2026-09-06).

**Shape and pinning**
7. Every arm of a batch pins its commit explicitly: `--pin-commit <sha>`. Never `--sync-to-main` on
   a batch. A pinned arm is unaffected by later landings on `main`.
8. The micro-batch (`--batch-size`) sets the ACTIVATION PEAK and the peak is a function of the
   architecture surface; `--grad-accum-steps` keeps the effective batch (exact gradient). A fit
   measured on one architecture is not evidence for another (ledger `ce43b4e9`: 4096 fit the stripped
   arm and OOMed at iteration 1 on the full surface; the full-surface shape on the 12 GB card is
   **2048 × K**). The desktop compositor holds ~1.1 GB of that card.
9. On a FORK: the parent's LR, `--batch-size`, `--n-steps` train, not the argv's (`--lr` sets only the KL ceiling,
   2 × it: type the parent's when it had its own); pin the rate with `--fork-lr`; the self-play pool auto-seeds from the parent. Every other untyped RECIPE knob (`--n-envs`,
   `--self-play`, `--grad-accum-steps`, `--ent-coef`, …) is the PARENT's, restored from its `metadata.json` and
   passed to the child typed (since 2026-10-14 — before it, a fork trained the parser's recipe unless the full
   recipe was typed; check the `--dry-run` `recipe :` line). On a RESTART nothing re-pins.
10. Register the read BEFORE launch: endpoints, comparator baseline by name, matched snapshot count,
    the floor (max pairwise difference among replicates), the kill conditions and the successor arm.
    The read is not renegotiated after launch. **A rule that is not in the ledger is not registered:**
    a relayed threshold cites its ledger entry, in one stated unit, or it is written there first
    (ledger 2026-09-06 · *REGISTRATION — the vf_coef restart rule*, where a relayed rule mixed log10
    with ratios and its three clauses overlapped).

---

## 2. At launch — the four layers, set up unasked

**Every long-running job gets all FOUR, at launch, without being asked** — the owner made the cron
half explicit ("set fallback cron (make this standard sop)"):

1. **OS-level watcher** — [`scripts/ops/watch_run.sh`](../../scripts/ops/watch_run.sh) under
   `nohup`: polls progress, ~35 min wedge limit, matches FAILURE words as well as progress,
   checks the arm-INVALIDATING `--sync-to-main` line, writes a status file. Survives a dead
   session. **It is RESUME-AWARE (2026-10-08):** the launcher restarts a crashed child by itself
   and the child log RESTARTS with it, so the watcher takes the crash COUNT and the run's end from
   the LAUNCHER log (`--launcher-log` is therefore required reading, not optional): each
   `Child crashed (exit N) ... crash #K` is a `CRASH:` event, an `Auto-restart` is `RESUMED:`, a
   child-log traceback is an `ERROR:` event, and it keeps watching. It exits only on `DONE:` (the
   launcher's `Training complete`, or a newer `final_model.zip`) or `FAILURE:` (the launcher will
   not restart, its pid gone with no completion line, `--sync-to-main`, wedged). Point the layer-3
   Monitor at `CRASH|RESUMED|DONE|FAILURE|WATCHER EXIT`; a `CRASH:` is information, not a page.
   Never hand-build a variant that counts child-log errors.
2. **OS-level chain** for multi-stage work, so stage N+1 starts without a session. Survives too. Between production
   arms this is the ARM CHAIN, `python -m main.ops.arm_chain run <chain.json>` ([`arm_chain.md`](arm_chain.md)): one
   tested supervisor for pre-launch, GO, the post-spawn guards, the arm end (completeness, K9(b) into a scratch stage,
   the thin, the dose), the records-only ship, the hand-off at the next arm's OWN pin, GPU windows between arms, and
   the canary logger. **Live since 2026-10-26 23:04**; the job-directory scripts it replaced are retired (§7
   step 9).
3. **`Monitor`** on the status file, filtered to terminal + failure lines only — owned by the
   Training Run session. The orchestrator does NOT watch the run **(owner, 2026-09-02)**; it is
   messaged. Under the arm chain it is `python -m main.ops.arm_chain monitor --chain <chain.json>`. **Nothing that
   holds a file open inside a run dir (a `tail -F`, a `less`) may outlive that run's END:** the arm end's thin refuses
   while any process holds the run dir, and the chain HOLDs with the GPU idle (10-27 03:14: an early `monitor` held
   `launcher_child.full.log`). The HOLD names the holder's command line; stop it by PID, then `clear-hold`.
4. **Fallback cron — every 55 MINUTES, never every hour (owner, 2026-09-06)**: the prompt-cache
   time-to-live is 1 h, so a wake inside the window re-uses the cached context and an hourly wake
   re-pays the whole prefix (the root `CLAUDE.md` alone is ~45k tokens). Prefer a drift-free INTERVAL
   (`/loop 55m <prompt>`, or a self-paced wake at 3300 s); if only a cron EXPRESSION is available,
   `3,58 * * * *` keeps every gap ≤ 55 min at the cost of one extra cached wake per hour. Off-minute
   alignment (never :00/:30). Longer gaps are fine when nothing needs checking that often — the rule
   is "never 60 ± a few minutes", the worst point on the cost curve. **While a run is LIVE, keeping
   this session's cache warm IS one of the cron's purposes, and a HEALTHY wake is SILENT and minimal
   (owner, 2026-10-04):** one cheap status read, then end the turn. No message, no subagent, no push,
   no new instrument. It acts only on a failure or an invalidating condition (below). Retire it when
   the run ends. Outside a live run, scheduling wakes only to keep the cache warm is still waste.

**Layers 1–2 are OS processes and keep the machine working if the session dies; layers 3–4 are
session-scoped and are what reach the owner.** Say that asymmetry out loud on every handoff: the
training survives a dead session, the alerting does not.

**The cron is the only layer that can REPAIR rather than notify, so its prompt must carry:**

- what the run is and its argv file path;
- the exact repair command per failure mode (a cron that reports is a slower watcher; a cron that
  relaunches is the actual defense);
- the arm-INVALIDATING conditions — `Pinned to` must read the registered sha, and a `--sync-to-main`
  line voids the arm: stop it, do not let it run. A cron that keeps a scientifically void run alive
  is worse than no cron;
- the notification policy below.

Retire the cron when the work lands (it auto-expires in seven days, but a wake on finished work is
noise). A log watcher matches only lines written AFTER it was armed, tracked as PER-FILE line offsets that persist across re-arms (a first use of a file starts at its current end; a line between one watch's exit and the next one's arming is never missed): [`alert_watch.sh`](../research_state/measurements/x26_exit_check_2026-10-15/road/alert_watch.sh) (`98cd814b`) is the pattern, since two watchers on 2026-10-15 matched stale lines already in the log. Never use a self-matching `pgrep` pattern in any of these layers (`[w]atch.sh`, not
`watch.sh`) — it has killed this session's own shell repeatedly, and inside a `Monitor` it fails
silently instead. Full trap list: `ORCHESTRATOR_SOP.md` §7.

**Notification policy (owner, 2026-08-23, extended 2026-09-06):** push on COMPLETION (all registered
parts done AND artifacts on disk, not "training stopped"), when BLOCKED on something unrepairable or
on a decision only the owner can make, and on a MAJOR FINDING (0–3 a day, by judgement). Never
routine progress — leg transitions, evals firing, healthy watcher ticks. One line, <200 chars, the
actionable part first. Bake this policy into every cron and watcher prompt, so it holds on fires that
land while the session is idle or mid-turn.

**Every status update carries MARGINAL fps, measured from CHECKPOINT MTIMES** (owner, 2026-08-23 —
the mtime method is the standard meter). SB3's `time/fps` is CUMULATIVE (num_timesteps ÷
elapsed-this-child) so it lags every regime change: a fresh run's bots-only warmup held it at ~950
while the true rate had already fallen to ~525 as self-play ramped. **The obvious fix is a trap** —
recovering elapsed as `T = step / fps` and differencing is exact in algebra, but `fps` is logged as
an INTEGER, so at 7M steps a 1-unit change moves T by ~30 s against the ~200 s between rows; the
derived marginals explode (6,008 fps was observed, physically impossible) and the error grows with
the run, so the numbers look plausible early and rot silently. With `--checkpoint-every-steps N` the
files land every exactly N env-steps, so the wall-clock gap between consecutive checkpoints is a
rounding-free rate. Quote a RANGE while the opponent mix is still ramping. Never reintroduce the
integer-fps derivative.

The launcher runs everything at `--nice 10`; a detached launch (`nohup … < /dev/null &`) is headless
automatically. Never run a Claude session inside the training tmux session (its cgroup).

**THE INSTRUMENTS ARE IN THE REPO, not in a session's scratch directory** (2026-09-07). They were
built here and lived in a session-scoped temporary directory with one arm's name compiled in;
they now take the run as an argument, resolve `models/` the way `utils.paths.main_models_dir()`
does, and REFUSE rather than default. `scripts/ops/` holds the shell layer, `src/main/ops/` the
Python instruments, and [`scripts/ops/README.md`](../../scripts/ops/README.md) lists every one
with what it measures.

| this layer / read | the command |
|---|---|
| layer 1, the OS watcher | `scripts/ops/watch_run.sh <run> --pid-file … --launcher-log …` |
| layer 2 between arms, the chain | `python -m main.ops.arm_chain plan / run / status / clear-hold / abandon / ship-records <chain.json>`; `live`, `canary`, `monitor` (the alert follower), `watch-files`, `monitor-filter`, `wait-pid`, `signal-if` ([`arm_chain.md`](arm_chain.md)) |
| MARGINAL fps, from checkpoint mtimes | `scripts/ops/marginal_fps.sh <run> [--target N:label]` |
| per-arm host RSS (a resume baselines after ITS first update) | `python -m main.ops.rss_watch --launcher-pid … --run … --fork-step … --status-file … --rows-dir …` |
| the run's CPU use by thread group and phase, its run-queue wait, its worker bursts (reads `/proc` only; [`core_split.md`](core_split.md)) | `python -m main.ops.trainer_cpu_profile sample --launcher-pid … --seconds … --out …`, then `summarize`; `burst` for the 4 ms view |
| which CPUs the trainer and the agents get, a queued split, a tree left narrowed by a killed A/B | `python -m utils.core_split show` ([`core_split.md`](core_split.md)) |
| the registered first-restart read | `scripts/ops/restart_read.sh <run> [--baseline …]` |
| the registered scalars, at the SOURCE | `python -m main.ops.tb_read <run> --last 20` — 🚨 on a FORK every live-tier TB reader reads the ARM's steps only (> the lineage `fork_step`; the parent's inherited prefix is cut and the first line says where; `--include-inherited` shows it) |
| the kill bars · the vf_coef framings | `python -m main.ops.killbar` · `python -m main.ops.vf_framings` |
| the plateau signal | `python -m main.ops.plateau_signal` |
| stall vs sawtooth · per-bot calibration | `python -m main.ops.stall_exhibit` · `main.ops.perbot_r` / `perbot_rank` / `negskill_null` |
| **a HIGH-POWER offline re-read** | `python -m main.ops.eval_trace_gen <run>@<step> --games N --sentinels K --out DIR` — a saved checkpoint's eval cycle regenerated OFFLINE on CPU at any size, for a read whose binding constraint is POWER, not effect size (the paragraphs below) |
| **the TRAINING-SIDE calibration** | `python -m main.ops.value_sidecar_read <run> --out <dir>` — mean V vs mean target, the Murphy decomposition and skill, sliced by turn bucket / opponent class / outcome / 1M step bucket, each with an EPISODE-clustered CI |

🚨 **EVERYTHING IN THAT TABLE IS A *LIVE* INSTRUMENT — the OFFLINE meters are a different tier and
are NOT run against a live arm for a verdict.** The live ones read TensorBoard events, the launcher
child log and checkpoint mtimes while all of those are still being appended to; the offline ones
(the runbook's offline-meter index: `main.elo`, `main.untaught_meter`,
`main.exploitability`, `main.dose`, `main.lineage`, `main.best_response_gap`, …) read a FINISHED
run's committed artifacts, play no part in the four watch layers, and write nothing under
`models/`. Two that a population-loop week reaches for, and which tier each belongs to:

| the read | tier | the command |
|---|---|---|
| the BEST-RESPONSE GAP — does a fresh exploiter's edge over the generalist FALL round over round? | **OFFLINE** | `python -m main.best_response_gap <exploiter run…> [--stat endpoint] [--allow-unmatched]` — per round × archetype from each run's own recorded vs-target cycles; REFUSES an unmatched budget / dose / regime, naming the cause. `--play N` also plays N fresh head-to-head games (a different REGIME from the series; the report keeps them apart) |
| the generation EXPLOITABILITY curve, from admission artifacts | **OFFLINE** | `python -m main.exploitability <artifact.json>` — plays nothing; the best-response NET extraction against a seniority-matched reference |

⚠️ **Those two do not predict each other.** The gap plays the TARGET ITSELF; the admission gate
plays a fixed THIRD PARTY. On 2026-09-21 the head-to-head winner was the most NEGATIVE arm on the
third-party gate. Quote them side by side, never one as evidence for the other.

🚨 **A CYCLE FROM `main.ops.eval_trace_gen` IS A DIFFERENT POPULATION FROM A LIVE EVAL CYCLE.** A live cycle
is sized for a training run (100 games against 12 opponents, an outcome quota that persists ~200 traced
battles a side); the generator re-plays a SAVED checkpoint offline on the Rust eval core at any size, with full
capture by default and the regime READ from the run's `eval_sentinel_greedy` (a run that recorded none is
REFUSED). Two frames differ in games, in opponent cells and in whether the traced battles are a random sample or
a loss-enriched slice, so never difference a generated frame against a live one, and difference two generated
frames only at the identical spec (a differing seed is fine). Core traces record NO win-prob head (F-LH-4), so
the win-prob readers refuse a core cycle until that head is recorded at eval. Calibration on EVAL battles comes
from the prober's `calibration` and `main.scaffolding_gauge --reliability`.

🚨 **A GENERATED CYCLE MUST SAY IT FINISHED.** A cycle whose workers die part-way still writes a well-formed
manifest (nominal `--games`, a recorded `selection`, capture rates of 1.0), so nothing else on disk separates it
from a finished one. The generator records `battles_expected` beside `battles_played` and a `complete` flag and
prints a loud INCOMPLETE line; read a side only when it says `complete`. ⚠️ This happened on 2026-09-09: a
generation ran out of a git worktree, the landing removed that worktree, and all four workers died at once
(`OSError: failed to make path absolute`); the cycle landed at 71% of its plan. **Run a long generation from the
MAIN checkout, never from a worktree you intend to land and remove.**

⚠️ **The sentinel count is clamped by what the run saved, and is never padded**: `--sentinels 6` on a run that
kept four snapshots (one excluded as a 50%-by-construction self-mirror) yields three. The manifest records
`sentinels_requested` beside `sentinels_used`; report the gap rather than the request.

⚠️ **Reproducibility is `--concurrency 1`, not `--workers 1`.** A shard's streams are keyed on
`(seed, opponent, shard index)`, so the worker count does not enter the result; above concurrency 1 several
battles of one shard share the process-global `random` stream the scripted bots draw from, a timing race, and
the manifest marks the cycle NOT reproducible.

🚨 **`value_sidecar_read` and the eval-battle reads ANSWER DIFFERENT QUESTIONS AND NEITHER SUPERSEDES THE OTHER**
(`gen3_value_sidecar_v1`, 2026-09-08). An eval read (a greedy trainee, a fixed roster, a quota that prefers
losses) asks whether the critic is calibrated on the **eval** distribution; `value_sidecar_read` reads the run's
own **training buffer**, scored against `win_target`, the label the BCE actually minimises. A disagreement is a
finding about GENERALISATION, not a defect in either instrument.

⚠️ **The sidecar cannot be reconstructed after the fact.** It reads the rollout buffer, which is
gone the moment `train()` returns; a run launched without `--value-sidecar` has no training-side
read available at any later date. It is ON by default under the win-prob critic (the only critic), which is the only
regime where `v` is a probability at all.

A session may still keep a scratch copy while an arm is live; the repo copies are the durable
ones and are what this document names.

### The trainer's CPUs: the pin at launch, the one-time A/B, the rollback

Which CPUs the trainer gets has ONE owner, `utils.core_split` ([`core_split.md`](core_split.md)); the default is the
`5+3` split and nothing changes it but the steps below.

- **Every launch pins the launcher with the owner's list**, never a typed one:
  `taskset -c "$(python -m utils.core_split trainer-cpus --launch)" python -m main.launcher …`, and HOLD if the read
  prints nothing or says a queued split `stays QUEUED` (`launch_x35.sh` does all of it, and reads the list with
  `--dry-run` in its pre-checks first). That read is also what makes a queued split active, and only when no trainer
  is live. `python -m utils.core_split show` names the split and each live tree's CPUs.
- **The A/B ran ONCE (2026-11-10, `rb_x35_x67ent_s6701`: no narrower arm passed, `5+3` kept; `core_split.md` §5).
  A re-measure runs only on the orchestrator's go**, on a fresh launch (it decides whether the trainer gives one or
  two of its five cores to the agents). After the run's third logged iteration,
  right after an eval has logged (no eval may fall inside its 7 minutes):

  ```bash
  A="$(python -m utils.core_split agent-cpus)"; D=<a scratch dir>; LP=<the launcher's pid>
  nice -n 19 taskset -c "$A" python -m main.ops.core_split_ab run --launcher-pid $LP --out-dir $D --check   # changes nothing
  setsid nohup nice -n 19 taskset -c "$A" python -m main.ops.core_split_ab run --launcher-pid $LP --out-dir $D \
    > $D.log 2>&1 &                                              # ~9 min: DETACHED; P = the python process's pid
  timeout 3300 bash -c "while [ -d /proc/$P ]; do sleep 5; done"; python -m main.ops.core_split_ab restore   # the ONE watcher (background)
  ```

  Never run it in a foreground tool call (the call is cut before the 9 minutes are up), and never under a job killer
  (`mem_cap.sh --max-s`, `timeout -s KILL`: a SIGKILLed driver restores nothing; the watcher's `restore` is what
  covers a kill, and does nothing after a clean exit). It narrows only YOUR
  launcher's tree, inside its own CPUs, for 8 s at a time, and puts the list back on exit, on an error and on a
  signal; `$D.log` ends with `restored: True`. Stop it with SIGTERM to its pid, never SIGKILL; after a SIGKILL, an OOM
  kill or `restored: False` run `python -m main.ops.core_split_ab restore`, then `python -m utils.core_split show`
  (no A/B MARKER line, the tree on the trainer list). It prints PASS / FAIL / INCONCLUSIVE per arm and one RESULT
  line. Report the RESULT line and `$D/record.json` to the orchestrator, and ship the record as a measurement. An
  INCONCLUSIVE arm is a fail; one re-run after the next eval is allowed when the cause was an eval, a moved control,
  a thin recording or an unverified segment.
- **Adopting** is `python -m utils.core_split set <split> --next-launch --note "A/B <record>"`, on the orchestrator's
  word. The live run keeps its five cores; the split takes effect at the next launch through a kit (the next run, or
  this run stopped and resumed), and `core_split.md` §7 step 4 is the check to run then.
- **Rolling back is agents first:** stop the run keeping the lease, `python -m utils.core_split set 5+3`, wait for
  an enforcer cycle with no `pinned` line, resume. Never widen a live tree by hand while agents hold the cores it
  would get.

---

## 3. During the run

**🤫 THE CADENCE IS SILENCE (owner, 2026-09-07).** *"We don't need so many updates from the training agent.
The training agent can merely wake up on the cron, hit the cache, and no-op. … we definitely don't need
extensive checks just to have back-and-forth conversations."* A cron wake is a cache-hitting NO-OP unless
something CHANGED: a registered verdict flips (the plateau signal, the draw-rate monitor), a
restart read is not KEEP, the run is blocked or crashed, or the batch completes. Otherwise run the
registered reads, bank the routine row in the ledger, send nothing. No new instrument unless a
registered read needs one. Measured 2026-09-06/07: ~55 messages in 18 h, most of them routine reads and
re-derivations that cost a conversation each where a no-op costs nothing.

**Amendment (owner, 2026-09-07): a quick one-liner every once in a while is welcome.** *"I am ok with
quick one liners of progress, eta, highlight or so every once in a while."* Silence is the default
BETWEEN events; an occasional single line — progress, an ETA, one highlight — is wanted. One line, no
reply expected, no back-and-forth, no scheduled digest, and never a reason to invent a check so there
is something to report.

**🚨 AMENDMENT (owner, 2026-09-11) — THE 2026-09-07 ONE-LINER ALLOWANCE IS WITHDRAWN, AND THE ROUNDS
BETWEEN SESSIONS ARE CAPPED.** *"why do you have so many routine wake ups? It seems you are churning
all the time… same thing for the training agent and lots of back of forths that go round after
round."* The per-cycle progress line was read as churn, not as the welcome highlight the 09-07
amendment intended, because it fired on a schedule rather than on an event. **The Training Run
session now sends exactly four things and nothing else:**

1. **the bank line at completion** — and the FULL dose table goes in the ledger entry, not in a
   message;
2. **a watch item firing** — a crash, a void condition, the >25 % timeout line, a stall-rate or episode-length breach;
3. **a MAJOR finding**;
4. **a point that needs a DECISION before a number lands** — sent ONCE, carrying the decision it
   needs, and answered once.

No per-cycle status lines. No mid-run dose tables unless a watch item fires. No acknowledgements —
an "accepted" message is itself a round. **The orchestrator's half:** refinements and corrections are
folded into the next read entry rather than landed one per round, and receipt is not acknowledged.

🚨 **A POLLING CRON WITH NOTHING RUNNING IS PURE CHURN — DELETE IT, do not slow it.** The wake itself
is the cost the owner named, so a cron survives only while an arm is live AND only to catch the four
items above; in REPORT-AND-WAIT there is nothing to poll, and the orchestrator's next message is the
wake. Re-create it on the next GO, written to this contract.

- **Pre-registered kill conditions are executed, not debated.** Under the win-prob critic (the only critic) stall rate
  and mean episode length are standing KILL conditions (a [0,1] critic cannot rank a timeout below a
  loss). Their instrument (G7 of the retired critic gate, 2026-10-25) is gone: read `signal/stall_rate`,
  `eval/mean_ep_len_vs_{bots,pool}` and `rollout/ep_len_mean` with `main.ops.tb_read` / `main.ops.stall_exhibit`
  and say which bar you applied (an EVAL-length bar is never applied to the train series). The famine pre-test
  (the named comparator at matched SNAPSHOT COUNT, the registry's floor) has no CLI either.
- **Never quote a mid-run ELO or delta.** The newest Bradley-Terry node is systematically inflated;
  read `<run>/snapshot_ladder/ladder.json` at run END, and compare runs at matched snapshot count,
  never matched step (`feedback_elo_reading_rules`).
- **First-restart checks:** the decision that is registered for it (today: `vf_coef` from the median
  of the last 20 rollouts' `grad/value_policy_logratio`, **read from the TB EVENTS**; ⚠️ on a run
  at `--diagnostics-every N > 1` — every fresh run from config v124 — `grad/*` exists on 1 update in
  N, so "the last 20" readings span 20·N rollouts: read the printed step span); `python -m
  main.sidecar_audit <run>` shows the pin is unchanged across the restart. One command:
  `scripts/ops/restart_read.sh <run>` — it reads the statistic from the events and prints the child
  log's figure only as a labelled CROSS-CHECK (warning above 0.10 log10, never deciding).
- **Read a scalar from the EVENTS, never the child log's table.** The table is a RENDERING — it
  drops the group prefix (`grad/value_policy_logratio` prints bare) and `--log-level periodic`
  UNDERSAMPLES it, and `launcher_child.log` is a ~1 MiB ring buffer that trims silently, so a
  "last 20" taken from it is the last 20 rows that still FIT. `python -m main.ops.tb_read <run>`
  reads the events, and WARNS on a missing tag instead of defaulting to 0. It has already caught
  two log-rendering misreads: an episode length reported as "falling" that was oscillating, and a
  metric read under the wrong group.
- **Landings during a live cell are announced to the Training Run session before they go to `main`**
  and name what changed in any file the arm's pinned tree also contains.
- **A single-sample reading is never a verdict.** Every registered instrument is read as the median
  (or the series) over the registered window — `grad/value_policy_logratio` swung a full decade
  between consecutive rollouts while its 20-rollout median sat at +0.15; three single-sample readings
  in one day would each have produced the wrong call (ledger 2026-09-06 · *REGISTRATION — the vf_coef
  restart rule*).
- **🧊 Compile sentinel (`--compile-trainer` runs, `gen3_compile_sentinel_v1`).** Every launch and
  every restart prints `🧊 [COMPILE LOCK] after the first rollout + update: max N cache entries per
  code object (limit 8, headroom H) …` — grep the child log for `COMPILE LOCK`; headroom at the
  shipped config is 5. TB `compile/recompiles_after_lock` and
  `compile/cache_limit_hits` must read 0 for the life of the process; the child's last word on it is
  `🧊 [COMPILE LOCK] released — learn() returned; 0 compile(s) after the lock` (the lock's scope is
  training; nothing compiled runs after `learn()` now that the final eval is deleted). **A `[CompileSentinel] FATAL`
  line means the learner recompiled after the lock, hit dynamo's cache limit (it would have run
  EAGER, ~1.75x slower, silently), or runs on a torch whose internals drifted** — the child exits
  `FATAL_CONFIG` (3) and the launcher does NOT restart it (no checkpoint is written on that exit;
  resume from the last periodic one). It is a watch item: read the FATAL's `Frames:` / guard-failure
  text, reproduce on a short fork with `TORCH_LOGS=recompiles`, fix the caller (add its signature to the region table and prewarm it — `compile_trainer.eager_extractor`, the old eager-route wrapper, is deleted), relaunch. `⚠️ [COMPILE REGRESSION?]` (train_ms > 1.4x the
  post-lock baseline for 3 updates; `compile/regression_flag`) is a WARN — check contention first.
  Detail: `designs/training/compile_flags.md` "The compile sentinel".
- **A live run's Tier-1 plateau tick (`python -m main.plateau tick`) is BLOCKING the GPU's next work**: launch it with
  `GEN3AI_BLOCKING=<why>` set, at nice 0 inside the agent cores (`taskset -c "$(python -m utils.core_split agent-cpus)"`), never at nice 19 — a
  started job cannot be reniced back down (RLIMIT_NICE 0). Measured 2026-10-19: 18 → 135 pairs/min, X34's fps
  unaffected.
- **A plateau STOP reads BOTH tiers** (2026-10-19): `python -m main.plateau status <run>` prints Tier 1, Tier 2 (the
  cycle monitor's `cycle_flag` verdict and the panel's, per check) and the TWO-TIER STATUS. `TIER1_PLATEAU` alone is
  a CANDIDATE: stop on `TRUE_PLATEAU`; the registered panel is `outside_v2` (six members, `--panel outside_v2`; `outside_v1`, its one-member predecessor, stays registered), and a
  stop on `PLATEAU_BUT_PANEL` must say "Tier 1 + the cycle monitor; no FLAT panel" in its record. A cycling flag
  counts only when its windowed size is MATERIAL (the size bar, 2026-10-19: `status` prints `size` and `counted`). Tier 2's rows come from
  `python -m main.cycle_monitor tick <run>` after each 10M checkpoint (CPU, rule 5b, under `mem_cap.sh`: the toy
  ≈ 10 min a check, production ≈ 1.5–2.5 h — not BLOCKING by default; a check is decided only once every earlier row
  is complete). `TREADMILL` (the monitor CONFIRMED) is never a plateau: population levers, not forks
  (`designs/endstate/design_league_decisions.md` §C).
- **Composition guard:** `reward/untracked_abs_mean` must read 0; the launch banner must match the
  registered composition (e.g. "1 TERMINAL + 0 PBRS + 0 BIAS").


### Process rules from three misfires and one script gap (X26's first days, orchestrator 2026-10-17)

Each rule is a thing that went wrong once; follow the pointer when you build the matching watcher, window or script.
**A GPU window INSIDE a live run is the launcher's `--gpu-window`** (`python -m main.launcher.gpu_window arm … --precheck …`,
then a bounded `guest`; [`../launcher/gpu_window.md`](../launcher/gpu_window.md)): it carries rules 1, 3, 4 and 6 in
code (an epoch trigger, HOLD on any unclean step, a precheck before arming, a request honoured only by the launcher it
names), and the lease stays with its holder. Ending a run and chaining across runs (a window BETWEEN arms included) is
the arm chain's ([`arm_chain.md`](arm_chain.md)); a hand-made script only for what neither does. A
run must be LAUNCHED with `--gpu-window` to take one.

1. **A time trigger uses an ABSOLUTE epoch with a sanity bound, never an `HH:MM` string comparison.** Compare `date +%s` against an epoch computed once at arming, and refuse a trigger whose epoch is in the past or more than the expected horizon ahead (a clock-string compare fires at the wrong day boundary, or never).
2. **A log watcher matches only lines written AFTER it was armed** (per-file line offsets that persist across re-arms): already in §2 above (`98cd814b`, `alert_watch.sh`; two watchers on 2026-10-15 matched stale lines). VERIFIED present 2026-10-17; build every new watcher on that pattern.
3. **A multi-step window script HOLDS on any mid-window failure or refusal**: it stops where it is, leaves the run paused with the state on disk, writes the reason to its status file and pages the orchestrator, instead of continuing to the next step (or auto-resuming) over a failed one. A window that cannot finish cleanly is a decision for the orchestrator, not for the script.
4. **Read a tool's usage text and preconditions before arming it.** `--help`, the script header and the leaf `CLAUDE.md` come first (its default arguments, what it assumes about the run, which flags it cannot take: e.g. `diag_bf16_canary`'s default `--ckpts` assume a FATAL zip, TASK_BACKLOG T51); arm it on a throwaway input before a live window, never first inside one.
5. **A canary UNCONFIRMED or FATAL: read WHICH ARM broke before acting, then raise `--canary-shift-max` only with the orchestrator's approval** (2026-10-19, the X34 u1700 misread: the log said "compiled DISAGREES with eager", but the arm past the margin was EAGER bf16). On a pin at or after `gen3_r1_yardstick_margin_v1` a yardstick (eager / fp32 reference) past the margin is a recorded event, the rung re-runs at M′ and nothing counts; the log says "compiled DISAGREES" only when the compiled arm failed, and the record carries each arm's worst row and an UNCONFIRMED / FATAL's weights (`policy_pt`). On a pin at or after `gen3_canary_near_margin_dump_v1` a PASS whose `bar_fractions` reach 0.9 also carries `policy_pt` and `near_margin`: that is the record to read before a margin decision. On an OLDER pin (X34 at `ae2d0901`), read `canary_verdicts.jsonl` `.watch.*.clip_margin.max_abs_dlogp`: if only `eager` / `"fp32 reference"` is past `.margin`, it is a yardstick tail, and the pin's only remedy is a `--canary-shift-max` raise on a resume. Every raise of 0.5 or less needs the orchestrator's approval (the code now refuses a value above `compile_regions.SHIFT_MAX_CEILING` 0.5, so a typo of 18 for 0.18 is refused at parse with its reason; 0.3 is the value ruled for the X34 / toy resumes, 2026-10-20; TASK_BACKLOG T52). Type it in the dry-run first and read the value back on the R1 rule line. The X35 toy / production resume rule (0 clip switches AND compiled/eager <= the family bar, judged only at a FATAL) is `python -m main.ops.canary_decide <run> [--family c0|x47 | --bar B]` (exit 0 RESUME, 3 HOLD); its registered bars are C0 2.64 (every production X35 arm and the toy C0), X47 2.40 (`designs/training/compile_flags.md`). **On a pin at or after `gen3_canary_row_bar_v1`** (records carrying `canary_rule_version: per_row_stage1`) the compiled arm is judged per row against min(6 x its row null, 0.72), so `--canary-shift-max` no longer loosens it (it moves only the relocation and the yardsticks), and `main.ops.canary_decide` HOLDs a FATAL whatever the bar: replay the dump (`python -m main.ops.canary_dump_replay --dump`) and take it to the orchestrator (`designs/training/compile_flags.md` "The per-row clip margin, STAGE 1"). **A per-PARAMETER refusal (the bf16 rule's "farther from the fp32 reference than 12 x eager") is not a margin event.** `--canary-shift-max` does not loosen it. A 0.3 raise relocates at 1.2, where golden row 9 alone carries some parameters' whole gradient (`compile_flags.md` "Slice-2-only refusals"). On a pin before `gen3_canary_param_null_v1` such a refusal on a single-row-carried parameter (`edge_bias.*_map`, a belief head, `flat_intent_head`) is the eager-draw lottery the 2026-10-30 GPU replay ruled CONDITIONING at five states, not a miscompile: archive the dump with its records and a `SHA256SUMS` and take it to the orchestrator. On a pin at or after it (records `per_row_stage1_param_null`) the bar is 12 x max(eager, the parameter's own fp32 dither null), so a refusal there names its null and is a real candidate: replay the dump.
6. **A trigger never matches its own log, nor a line written before it was armed** (2026-10-19: the X34 chain's "armed" line QUOTED its trigger text `X26STOP: X26 STOPPED`, and a whole-file grep fired on it at once; a second guard held). Count only lines past an offset taken at arming, anchor the match (`^[<ts>] TAG: …`), and never echo the trigger string in the script's own output. Test on a synthetic file: a real line matches, a line quoting the text does not.
7. **Every signal to a process goes through an identity gate** (`python -m main.ops.arm_chain signal-if <pid> <ERE> [--signal S]`: signal only if `/proc/<pid>/cmdline` matches, exit 2 otherwise), never a bare `kill` after an unchecked echo (2026-10-18 A3 stop: the identity line did not print and the signal went anyway).
8. **A launch driver is resumable from the start** (owner, 2027-01-01): its registration says in advance that a stop for a reboot is a valid restart and how each guard reads across it, and it ships a `resume` verb tested on a stand-in launcher. Its own `run` must pass over a resumed run that has finished. Model: `designs/research_state/measurements/sample_tune_amendment_restart_2027-01-01/`.


---

## 4. Killing and relaunching

1. Kill by EXPLICIT pid (`pgrep -af <pattern>`, read the matches, `kill <pid>`), the LAUNCHER's. Never `pkill -f`
   (it matches the killer's own shell; it has killed a launch). The trainer saves `final_model_interrupted.zip` at its
   next SAFE POINT: after the update in flight (~41 s median, 50.6 s max), or one host step into an eval. Past 120 s it exits
   WITHOUT a save and the last periodic checkpoint is the resume point; the launcher SIGKILLs at 150 s
   (`gen3_deferred_abort_v1`, `src/main/launcher/CLAUDE.md`). A forced checkpoint (SIGUSR1 / the `c` key) waits the same
   way. Read the LAUNCHER's exit: 0 with `Quit complete` = the stop's save exists; 9 with `🛑 UNSAVED stop` = it does not
   (`designs/launcher/crashes_and_exit_codes.md`, row 9; the line names the checkpoint to resume from).
2. **An arm is not killed until the pid is gone and the GPU is free** — verify with `ps -p` and
   `nvidia-smi`. A session restart does not kill a launcher child; "killed" was once said for an arm
   that then ran 7 more hours (ledger `81016942`).
3. Never delete the dead run dir. Move it aside with a suffix naming the cause
   (`models/<run>.OOM_4096`) so the incident entry has its evidence; retention policy handles it later.
4. Relaunch under the SAME run name and pin when the fix is a resource shape or an operational
   defect; a SCIENTIFIC change (a flag the read depends on) is a new arm with a new registration.
5. A killed arm's lease is released (`scripts/ops/gpu_lease.sh release`) once the GPU is verified free, or the
   next holder is refused against a dead run; a relaunch takes it again first (§1, step 0).
6. Bank the incident in `designs/research_state/ledger.md` in the same hour: what died, the
   traceback's call site, the evidence that was already on disk, the durable lesson. The Training
   Run session banks routine incidents on its own run; belief-changing ones go to the orchestrator.

### Stopping for Windows, and coming back

The owner plays Windows games on this box, so a reboot can come within minutes. `scripts/ops/box_pause.sh` (the owner types
`gen3ai-windows`; code and rules: `src/main/ops/box_pause.py`) has three verbs. None reboots, uses root or starts training.

- **`stop`**, before: every run saves and exits, each save is read whole, then `SAFE TO REBOOT` or `NOT SAFE YET`. It writes
  `~/.local/state/gen3ai/box_pause.json`. `check` only looks.
- **`after`**, once back: each run that was cut off, its newest sound save, and the exact command at the same pin. It works
  without a marker too (a reboot nobody announced).
- **Then:** the card (`python -m utils.gpu_health`), a new lease (the old holder died with the box), and the resume: a
  registered experiment through its own driver or resume script, anything else by the printed command, `--dry-run` first.

| how it stopped | what is lost (production recipe) |
|---|---|
| `stop`, or SIGTERM / SIGHUP to the launcher | the rollout being collected, at most ~98k steps (1 to 2 minutes). Its steps are counted and not learned from |
| a power cut, or a plain reboot that kills it mid-save | back to the last periodic checkpoint: up to 1M steps, ~15 minutes, trained twice |
| the launcher alone is SIGKILLed | the same. Its trainer dies within seconds, on its closed output pipe, without a save |
| any of them before the first checkpoint | the whole start |

**A power cut cannot leave `latest.txt` on a partial file:** the zip, the magnet's weights, the `.json` and the pointer are each
written to a temp file, fsynced and renamed, the pointer last (`designs/training/checkpoint_writes.md`). Measured 2027-01-01 on the
real launcher and trainer (CPU, `--debug`): killed, its event file, logs and `.jsonl` cut mid-line and a partial temp zip left
beside the checkpoint, the run resumed cleanly.

**Restored:** the network, the optimizer and its rate, the step count, the cosine's start, the adaptive batch's K, the magnet and
its refresh clock, the opponent pool and its records, the eval clock, the cumulative team table. **Not restored:** the random state (a new
segment seed from `--seed` and the step, so no game is replayed), games in flight, and the KL controller's memory (its KL
average, its cooldown, the rate average a cosine would start from), which warms up again.

### GPU fault (2026-11-28; the same shape on 11-01 and 12-21)

**Symptoms.** The kernel log shows NVRM `Heartbeat timed out` (the GSP firmware), then `Memory Subsystem Error`,
`Xid 175` and `Xid 154 … to 0x1 (GPU Reset Required)`. **CUDA does not raise**: reads return stale data, so the first
visible sign is a downstream guard, e.g. a Rust env `CallerError` ("p2 action 4 is not legal here"). Then the child
writes a (forensic) exception save off the dead card, very slowly (28 min at ≈ 1.1 MB/min), and a thread hangs in the driver's
teardown, so its parent cannot reap it. The pid an Xid 175 names is the first caller to wait on dead firmware, not
the cause: on 12-21 it was a CPU-only Kakuna peer, started after the last heartbeat (`torch.cuda.is_available()` opens the
driver even with every GPU hidden). CPU lanes can no longer open it (`src/utils/cpu_lane.py`), so a pid named from now on is a GPU process, a process
outside every lane, or a read played from a pin older than the lane (`designs/tools/reads.md` §3). An Xid 43 on its own is one application's channel: advisory, not this.

**The probe.** `python -m utils.gpu_health` (`--json` for the report) reads `nvidia-smi -q` and this boot's kernel log;
it is read-only, bounded, and opens no CUDA context. Exit 0 OK, 3 FAULT, 4 UNKNOWN. The reset-class Xids and the
supersede rules are in its docstring.

**The launcher acts on it** (`src/main/launcher/gpu_fault_gate.py`). A CUDA launch probes at its preflight, every 5 min
while the child runs, and after every child exit. On a FAULT it shows `🛑🛑 GPU FAULT … will NOT restart`, writes
the marker, SIGKILLs the child (a SIGTERM would ask it for one more save off the card) and exits **10**. A child still
alive 60 s after its SIGKILL is left behind, and the launcher exits 10, or **11** when the probe did not say FAULT
(`designs/launcher/crashes_and_exit_codes.md`).

**The marker.** `~/.local/state/gen3ai/gpu_fault.json` (`python -m utils.gpu_health marker`) means: a run stopped on
this card's fault, its newest save may be untrusted, and every CUDA launch is refused (exit 10) until the
orchestrator or the owner clears it, after a clean probe (step 4; the owner, 2026-12-24: "you can always just clear
it"). No other agent or session clears it. The marker records the run dir, the child PID and the fault lines with
their times.

**Recovery order** (the owner's steps are marked).
1. Do not resume from a save written after the fault: no `final_model_exception.zip` (a crash save is forensic and no
   longer moves `latest.txt`, `designs/launcher/crashes_and_exit_codes.md` row 1), and no checkpoint whose mtime is
   later than the marker's first fault line.
2. Check that the run's `latest.txt` names the last clean periodic checkpoint (run-relative, e.g.
   `checkpoints/checkpoint_<N>_steps.zip`); repoint it only if a checkpoint was committed after the fault (or a run
   pinned before this rule wrote the crash save). Resume with `--model` naming it.
3. Reset the card with `sudo nvidia-smi -r` (the owner's NOPASSWD grant covers exactly this). It refuses on the
   primary (display) GPU, and then **a reboot is needed, which is the owner's call**. Push the owner.
4. Once `python -m utils.gpu_health` reads OK, the orchestrator (or the owner) runs
   `python -m utils.gpu_health clear --reason "<what was done>"`. This
   moves the marker to its history and acknowledges the kernel lines logged before the clear. Bank the incident (step 6).

**For window-chain and waiter authors.** Never block in a bare `wait` on a launcher or trainer PID: a child stuck in the
driver blocks it for ever. Poll instead: wait on the PID in a bounded loop, and each pass check
`python -m utils.gpu_health marker` (exit 3 = present) or the probe (exit 3 = FAULT). On a fault, or a launcher exit of
10 or 11, HOLD with one loud line naming the marker, and launch nothing on the card.

---

## 5. Reading and banking

- One command per registered read: `python -m main.untaught_meter … --control <continuation arms>` for the untaught
  meter (a frozen-parent delta overstates a fold); `python -m main.exploitability` for the
  best-response curve. Every consumer prints which baseline it resolved.
- Every delta carries its confidence interval and one word of the evidence vocabulary:
  SIGNIFICANT / WITHIN FLOOR / NOT DETECTED / EQUIVALENCE SUPPORTED / REFUTED / UNVERIFIED. A floor
  is the max pairwise difference among replicates, never the smaller bar. Cluster over the real unit
  (teams, battles), never pooled rows.
- The ledger is append-only and WINS any disagreement; `designs/research_state/UNDERSTANDING.md` is
  fixed to match it in the same pass whenever a belief changes.
- **A read is validated at the SOURCE before it is quoted** (owner, 2026-09-06 — GIGO vigilance): the
  resolved checkpoint file and rung, the team manifest actually loaded, the opponent actually played, the
  metric's definition in code (units, sign, denominator). An eval once ran against the wrong team set and
  was believed for two rounds; a result that looks impossible is verified at the artifact, not explained.
- **Every code and cell letter carries a human description in the same sentence when written for the
  owner, on EVERY use** (owner, 2026-09-03, repeated 2026-09-06): "C1, the fold with the distillation
  loss switched off"; "R4DOSE3, the fold at double v8's step size" (historical examples of the
  rule: the fold lever itself is deleted, deletion pass L3). Not just the first use — the owner
  reads on mobile and out of order, and a bare code "means very little" to them. Ledger entries may
  keep the bare codes (they carry the pin tables) but open with the description. Full rule and the
  self-check: `ORCHESTRATOR_SOP.md` §5.
- Reports to the orchestrator lead with the verdict, the evidence tag and one number with its
  interval; the orchestrator carries it to the owner at the design-doc level (`ORCHESTRATOR_SOP.md`
  §5). Detail belongs in the ledger entry the report names.

---

## 6. Never

- Write under `models/` from an agent; start training or the launcher from an agent.
- Touch the Showdown servers on :8000 / :8001; a throwaway server takes a unique 9XXX port.
- `git add` / `commit` / `push` from the main checkout; every edit lands from a worktree branch.
- Import a `__main__` module to inspect it (one did start a training run).
- Quote a measurement taken on a busy box as a measurement; a timeout is never a semantic outcome.
