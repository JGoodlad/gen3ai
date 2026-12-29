# Testing — the full chapter

Moved verbatim out of the root `CLAUDE.md` on **2026-09-07**, when the root was reduced to a
constitution + command card + map (~10k tokens, loaded into EVERY session including every
subagent's). **The root keeps the command table, the tier markers, the STATIC-GATE TABLE (one row per `pytest.mark.static`
file — `python -m utils.static_gates` lists them, `src/utils/static_gates_test.py` pins the counts) and the binding hazards; this file is the detail behind them.**

Covers: running beside a live training run (contention-scaled timeouts), the two-axis tier system,
file-naming conventions, which command to run, the static gates, the fuzz-test pattern and its
reproducibility rules, the reward golden, and the benchmarks.

---

## Running Tests

### Running beside a live training run (`gen3_contention_robust_timeouts_v1`)

**The box normally carries a production run**, so any wall-clock timeout measures the spare capacity
as much as the code. This voided three separate investigations and produced one dangerous artifact:
`bridge_impl_parity_test` counted a per-battle TIMEOUT as an "unmodeled move" SKIP, so a starved run
reported 39/40 bogus skips as a **clean pass** that blamed the Rust port for the load average.

Bounds are now **scaled by measured CPU contention** (`src/utils/contention.py`): the per-battle
bridge timeout, every child-REAP timeout, the eval-cycle hung-cycle bound and the poke-env
`race_get` watchdog all read `scale_timeout(...)` at CALL time, where the factor is
`max(1, loadavg / len(sched_getaffinity))`, clamped to 12x. **On an idle box the factor is exactly
1.0, so nothing changes.**

The rules that follow from it:

- **A timeout is never a semantic outcome.** It gets its own bucket, and a run whose timeouts exceed
  25% of attempted battles is declared INCONCLUSIVE rather than reported.
- **Every timeout message self-diagnoses** (`describe_contention()`) — load average plus the `ps`
  command — so a starved failure ends an investigation instead of starting one.
- **Benchmarks get the OPPOSITE treatment: warn, never stretch.** A benchmark's output IS the
  measurement, so scaling its bounds just buys a confidently-reported wrong number.
- **Prefer `ProgressDeadline` (bound the IDLE gap) over a total-duration cap** wherever incremental
  progress is observable — contention stretches duration, but only a real wedge stops progress, and
  a duration cap conflates the two by construction. **Scaling does not rescue a cap**: the factor is
  `loadavg / cpus`, while a starved subprocess slows by a multiple of it. Keep a total as an opt-in
  **livelock** backstop only.
- ⚠️ **A test that PRINTS a diagnostic must not print it in the format of a measurement.** A unit
  test fed synthetic counts into the real warning function and emitted a line indistinguishable from
  a live starvation reading — and it was taken for one during the very investigation that found it.
  Its label is now `SYNTHETIC unit-test sample`.
- **`GEN3AI_TIMEOUT_SCALE=N`** forces the factor. **Run the suite under `GEN3AI_TIMEOUT_SCALE=6`
  after touching any of this** — it proves no test depends on a raw constant the helper scales, and
  it caught two real ones.

The eval cycle is the path MOST exposed, since it runs concurrently with training by design: firing
early does not merely lose a cycle, it collects **partial** results that flow into the curriculum
ramp, the promotion gate and the ELO fit — and a truncated sample is whichever shards got scheduled,
not a random subsample. Measurements + the incident record:
`designs/research_state/claude_md_archive/contention_measurements.md`.
### Test TEMP DIRS live on the real disk, each session has its OWN, and a PASS leaves nothing (`gen3_test_tmp_on_disk_v1`, `gen3_session_private_tmp_v1`)

`/tmp` on this box is **tmpfs** — RAM plus a FIXED 1,048,576-inode table. On 2026-09-30 its inodes
went 42% → 61% in 15 minutes: each concurrent `-n 2` routine gate retained a
`pytest-of-<user>/pytest-NNNN` of ~80k files (~900 per frame-building test), five sessions were
alive across worktrees, and pytest's default keeps the last 3 on top of the in-flight ones. Three
rules fix it at the source:

- **WHERE** — the root `conftest.py`'s `pytest_configure` (tryfirst) sets `tempfile.tempdir` and
  `$TMPDIR` to `_test_scratch_root()`: `$GEN3AI_SCRATCH`, else `~/.cache/gen3ai/tmp` — the same
  root the K3 compile caches use. So `tmp_path`, every bare `tempfile.mkdtemp()`, every xdist
  worker and every subprocess a test spawns land on disk. A tmpfs/ramfs root is **REFUSED** with a
  `UsageError` naming `$GEN3AI_SCRATCH`.
- **WHOSE** — a session's basetemp is `<scratch>/pytest-of-<user>/session-<pid>-<starttime>`, named
  for the process that owns it (`utils.pytest_session_tmp`), never the next `pytest-N` of a
  directory every concurrent session shares. pytest numbered those and spared a live session's by a
  `.lock` younger than three days: a clock, not a liveness read, and a session's exit cleaned the
  others'. Now the only cleanup that reaches a session's tree is the sweep of a DEAD owner's, run at
  each new session's start: owner liveness is `/proc` (`utils.procfs`, `(pid, starttime)` so a
  reused pid is not the owner, never `kill(pid, 0)`, which reads a sandboxed shell's other agents as
  dead); of the dead owners' trees the newest `tmp_path_retention_count` (1) younger than 24 h stay
  for the post-mortem, the rest go. The same rule sweeps the per-process compile caches
  (`gen3ai_pytest_compile_<pid>_*`). A basetemp the user gave (and every xdist worker's, which xdist
  sets to `<controller's>/popen-gwN`) is left as given.
- **HOW LONG** — `pytest.ini` sets `tmp_path_retention_policy = failed` and
  `tmp_path_retention_count = 1` (pytest 9.0.3 in both `gen3ai_stable` and `gen3ai_torch28`): a
  passing test's `tmp_path` is removed at its teardown, a passing session's own tree at the
  last `pytest_sessionfinish` (pytest only does this for a numbered dir, so the conftest does it for
  the given one); a FAILED test's dir and a failed session's tree are kept.

Pinned by `src/utils/pytest_tmp_on_disk_test.py` (a CHILD session `-n 2`; fails on a revert of the
WHERE or HOW LONG half) and `src/utils/pytest_session_tmp_test.py` (real child sessions at once: a
held session's tree, aged ten days, survives a passing and a failing neighbour's start and exit; the
retention count is a unit case with injected liveness; a child whose `os.kill` answers ESRCH for every other pid still spares a live
owner's tree and compile cache; it fails on a revert of the conftest wiring or of the `/proc` read).
⚠️ A deep `tmp_path` can exceed a unix socket's 108-byte `sun_path` — bind by a RELATIVE name from
inside the dir (as `src/main/ops/tmp_sweep_test.py` does). Hard-coded `/tmp` defaults that remain
for bulk data: `main/ladder_drift_scan.py --cache /tmp/psreplays` and `/tmp` defaults of the
remaining fuzz scripts (scripts, not collected).

### A test that starts a server CLAIMS its port (`utils.ports`, `claimed_port`)

A port picked by bind-and-release (`bind(("127.0.0.1", 0))` then `close()`, or the old
`anchors.server.pick_port`) goes to every session that picks before the first server binds: the
`peer_patience` pair both took 9500 under `-n 2`, and the box runs several sessions and live Kakuna
lanes at once. Take the root conftest's **`claimed_port`** fixture (`take() -> int`, released at the
test's end; `utils.ports.claimed(lo, hi)` is the `with` form for a module-scoped fixture or an async
helper): an exclusive `flock` on `<port>.lock` in `utils.ports.PORT_LOCK_DIR`
(`~/.claude/jobs/x35_kakuna_ports`, the directory the Kakuna lanes and a standalone `main.anchors`
read claim in, so it excludes all of them), from `TEST_PORT_RANGE` 9600-9699 (clear of the lanes' 9540-9599
and the anchors default 9500-9599), held while the server binds and serves. `pick_port(range, lock_dir)`
is the same claim for the production path, held for the process (`release_port` drops it early; the
anchors CLI drops it when its read or dry run ends and the conftest at every test's end); a test of
it passes a `tmp_path` lock dir. Pinned by `server_test.py` (eight threads never share a port;
a claimed port is refused to the next picker, in another process too, until it ends; a Kakuna lane's
claim is respected; each fails on a revert to bind-and-release) and `ports_test.py`. A port that must stay
CLOSED (a dead proxy) needs no claim, and an in-process `websockets.serve(..., 0)` has no window.

### A trainer or launcher a test starts DIES WITH THE TEST (`utils.child_guard`, 2026-11-13)

A test that starts `main.launcher` or the trainer (a `runpy` runner, the script path, `-m main.launcher`) starts it
through **`utils.child_guard.guarded_popen` / `guarded_run`**, never a plain `subprocess` call. Why: a peer's
`timeout 900 pytest` killed pytest but not the launcher's tree (`main.b1.resume_check.run_smoke`'s smoke), and an orphaned
`--debug` trainer ran three hours, so the BOUNDARY-1 driver saw "something is live" at the next run boundary and HELD
the GPU idle. `try/finally: proc.kill()` covers an exception and only the DIRECT child; a SIGTERM or SIGKILL of pytest
runs no `finally`.

The mechanism changes nothing a launcher or trainer does: the child leads a SESSION of its own (the launcher keeps its
trainer in its session, `rust_env_proc` stays in the trainer's, so the tree is ONE session) and a small detached watcher
holds a LEASH pipe whose write end only the test process keeps. When the leash is cut (the test process dies by any
signal, or its `Popen` is dropped) or its parent pid changes, the watcher SIGTERMs every group of the child's session
and SIGKILLs the rest after `GRACE_S` (5 s); it exits once the session is empty. `guarded_run`'s timeout kills the whole
tree where `subprocess.run` kills the direct child. Not `PR_SET_PDEATHSIG` (`utils.mem_cap`'s supervisor is a direct
child): the kernel clears it across `fork`, so it would reach the launcher and miss its trainer. A descendant that
`setsid()`s itself leaves the session. Pinned by `src/utils/child_guard_test.py`: an intermediate process starts a
guarded launcher-shaped tree and is SIGKILLed or SIGTERMed, and the whole tree must be gone (fails on a revert of the
watcher); and a scan refuses a plain `subprocess` call in any `*_test.py` or in `resume_check.py` whose argv names the
trainer or the launcher. A trainer's own death takes its `rust_env_proc` workers with it (the worker exits on EOF of
its stdin pipe, `src/rust_env/src/bin/rust_env_proc.rs`).

The trainer has its own backstop for a `--debug` smoke whose parent died (`agents.training.watchdog`, started in
`main.train.config`): it exits when reparented. Its message used to be printed BEFORE the `os._exit`, and a launcher's
child writes to a pipe the dead launcher no longer reads (`PYTHONUNBUFFERED=1`), so the `print` raised
`BrokenPipeError` and killed the watchdog thread first (measured: alive 12 s after the parent's death); the exit now
runs in a `finally` (`watchdog_test.py`, the pipe case).

### A stop-signal handler never outlives its test, and a fork pool never depends on one (`utils.stop_signals`, 2026-12-25)

**The incident.** A routine-tier run stopped for an hour holding the gate lock. One pytest worker sat in
`multiprocessing.Pool.__exit__` → `terminate` → `join` (`human_data/snapshots_test.py`), waiting for a forked pool
worker that would never exit. Two things had to be true, and both were on main:

1. **Handlers left installed.** A dozen tests call the trainer's `_setup_signal_handlers` in process and never put
   back what was there (`checkpoint_commit_test`, `run_dir_gone_test`, `final_model_sidecar_test`,
   `disk_guard_wiring_test`). The trainer's SIGTERM handler only RECORDS a stop request and returns. After such a
   test the worker, and every process it forks, carries it.
2. **A fork pool relies on SIGTERM.** `Pool.terminate` takes the task queue's read lock itself, never releases it,
   then sends SIGTERM to the workers and joins them. A worker that is not already inside that lock blocks on it, and
   SIGTERM is what ends it. With a handler that returns, the worker records the request and waits for ever. With
   both pool workers idle it takes a lost race for the lock, which is why the same test order passed an hour
   earlier.

**The two guards** (each has a test in `src/utils/stop_signals_test.py` that FAILS, bounded by its own timeout, when
the guard is removed; the hang itself is reproduced there on purpose):

- The root conftest's autouse fixture `_no_stop_signal_handler_outlives_its_test` puts SIGTERM / SIGHUP / SIGINT /
  SIGUSR1 / SIGUSR2 back after every test and NAMES the test that left one changed: a `SignalHandlersLeftWarning` in
  pytest's warnings summary (13 tests on 2026-12-25). It is a warning, not a failure: a new polluter is visible in
  the gate's output.
- `utils.stop_signals.default_in_child` is the `initializer` of every production fork pool (the `human_data` tools,
  `live/replay_scan`, `x50_r1`): a worker resets those signals to the default, so the pool's shutdown does not
  depend on its parent's handlers. A `spawn` pool needs none. `stop_signals_test.py` scans `src/` and `tools/` and
  refuses a fork pool without it.

**The trainer is not exposed**: it sets the `spawn` start method and starts its children by `exec` (the Rust core,
Node), which resets a caught handler; no code under `src/agents`, `src/main/train` or `src/utils/rust_env` forks a
pool (read from the code, not from a traced run).

### A long-lived process stays under 1,024 descriptors, and nothing breaks when it does not (2026-12-25)

This box's descriptor limit is 524,288, so a process can pass 1,024 open descriptors with no symptom, until one call
that cannot take a high-numbered one meets it. A ship gate went red that way on 2026-12-24 (two unrelated tests, in
whichever pytest worker had accumulated the most).

- **The leak.** The eval ledger's index kept one idle SQLite "keeper" connection per database path for the life of
  the process: 4 descriptors each, never closed. A census of the routine tier (descriptors open before a test
  file's first test and after its last, per worker) read 2,009 left open across three workers, 1,966 of them
  keepers, and one worker at 1,034; `refcal/cross_test.py` alone left 344 on deleted temp ledgers. The table is
  bounded at its source (`eval_ledger/incremental.py`: a deleted or replaced database's keeper is closed, at most 16
  stay, least recently used first; `eval_ledger/keepers_test.py`). The five largest growers, re-run in one worker,
  now peak at descriptor 77.
- **The call that broke.** `select.select` raises `ValueError: filedescriptor out of range in select()` on a
  descriptor NUMBERED 1,024 or above. Every wait on a pipe goes through `utils.fd_wait` now
  (`readable(fd, timeout)` / `readable_of(fds, timeout)`: `poll`, any descriptor number, the same readiness
  semantics; a kept `Waiter` costs 0.57 µs a call against `select`'s 0.60, the one-off form 0.96:
  `python -m utils.fd_wait_benchmark`). `fd_wait_test.py` holds pipes above 1,024 at each fixed site (the process
  front end's `_read_exact`, the child guard's watcher, whose leash keeps the test process's number) and REFUSES a
  new `select.select(` anywhere under `src/` or `tools/`.
- **What else leaks** is small and not fixed: launcher tests leave `launcher_child*.log` handles (2 to 10 a file), a
  few tests leave pipes; about 60 descriptors in a whole run.
- **A live trainer** held 67 descriptors five hours into its run (27 GPU device files, 21 pipes, one keeper), the
  same 84 minutes apart: it is nowhere near the limit.

### A stand-in process whose ARGV a test reads: wait for the argv, never for a clock (`utils.proc_argv_testing`, 2026-11-16)

`Popen` returns an instant before the kernel publishes the new argv: `/proc/<pid>/cmdline` reads `''` right after
`Popen(["sleep", ...])` on 4-5 % of calls (measured on the agent cores), and shows `bash`'s argv for longer after a
`bash -c "exec -a NAME sleep"`. Every reader that matches a cmdline (`procfs.cmdline`, `procwatch.signal_if`,
`armend.wait_end`'s `main.launcher` identity check) reads that as an identity MISMATCH, so `armend_test`'s
`test_a_dead_wrapper_with_a_live_launcher_keeps_the_wait_going` failed 36 of 400 in-process calls (2 of 20 file runs)
and `procwatch_test`'s identity test had the same red on 2026-11-10. A test that reads the argv of a process it just
spawned spawns it with **`spawn_sleeper(secs, name=None)`** (`argv[0]` set through `Popen(executable=...)`, no shell
stage) or waits with **`wait_argv(p, equals=, contains=)`**: both poll the observable condition, bounded, and their
expiry raises `FixtureError` (a broken fixture, not the code under test's verdict). A bash fixture does the same before
it publishes a pid (`testing_fakes.FAKE_LAUNCH_SH`). A `time.sleep(0.2)` "until the exec has happened" is the same flake
with a longer window; never add one.

### Test tiers — TWO AXES, and keeping them apart is the point

A marker says **what a test NEEDS** (capability). A separate marker says **what it COSTS** (`slow`).
Collapsing those into one axis is what the old single `integration` marker did, and it failed in
**both** directions at once.

| Marker | Answers | Values |
|---|---|---|
| capability | *can this run here?* | *(unmarked)* · `integration` · `sim` · `browser` · `e2e` |
| **cost** | *should this run routinely?* | **`slow`** (the one that deselects) · `static` (a budget tier that deselects NOTHING — below) |

| Tier | Needs | Count (2026-08-23) · duration (2026-08-14) |
|---|---|---|
| *(unmarked)* | nothing — pure in-process | 6570 tests, **127 s** serial (~56 s at `-n 4`) |
| `integration` | an out-of-process dep, no battles, no browser | 158 tests, ~16 s total |
| `sim` | real battles in-process via the bridge, no server | 60 tests, ~100 s total |
| `browser` | headless chrome | 57 tests, **~19 s** (re-measured 2026-09-29, quiet box, 5 runs 18.0–20.3 s; was 1426 s) — NOT `slow` since 2026-09-29: it runs in the ROUTINE gate (a busy box skips a timed-out probe as inconclusive) |
| `e2e` | a live Showdown server | run directly as scripts |
| `slow` | *(orthogonal)* minutes, not seconds | the count moves with every commit: `pytest src/ -m slow --collect-only -q` prints it (the same collection the status file's rows are checked against) |
| `static` | *(orthogonal)* a static gate: ~free warm, a bounded COLD-cache cost — its own 180 s budget, still in every tier | every static gate's file (`docs/DEVELOPING.md`'s table; `tier_budget_guard_test._STATIC_GATES` declares them) |

**Counts are dated on purpose — RECOUNT before quoting one** (`pytest -m <tier> --collect-only -q`);
this corpus moves faster than the doc describing it. Durations were taken on a quiet box and have
not been re-taken, because a duration measured beside a live run is not a measurement.

🚨 **MEASURE BEFORE YOU TIER — the intuitive answer was wrong, TWICE.** In 2026-08 the **browser**
tests were 88% of the whole integration tier (1426 s of 1623 s), and this doc blamed "a fresh
headless chrome at ~25 s of cold start" — UNMEASURED. Measured 2026-09-29, both that and the next
guess (the 20 s `--virtual-time-budget`) were wrong: bare chrome starts in **0.37 s**, the budget
(20,000 → 500 ms → none) moved nothing, and the 25 s was a **D-Bus keyring timeout** paid by any page
touching chrome's network stack — `--password-store=basic` took it to 0.65 s per page. With one
browser per module over the DevTools pipe (`src/utils/headless_chrome.py`) the tier is ~19 s. Tier
by the profile (`pytest -m <tier> --durations=0`), not by which subsystem feels riskiest — and
**time the cause before you name it**.

🚨 **Cost tracks battle COUNT, not "does it battle"**, so `sim` cannot be the marker that decides
routine cost — `slow` is. `gen3_data_obs_parity` (the obs golden's byte test; since P6 slice 6c its successor is `golden_obs_core_test`) is battle-backed and CHEAP, and putting it behind
the old `-m "not integration"` gate is exactly how it rode main RED three separate times.

**A tier is DECLARED, never inferred.** Cost arrives transitively, so neither a filename nor an
import graph can classify a test (30 collected files transitively reach the battle runner, nearly
all millisecond unit tests). The root `conftest.py` enforces the only signal that IS cost: **an
unmarked test that overruns a 30 s budget is reported and told which marker to take**
(`GEN3AI_SKIP_TIER_BUDGET=1` opts out). It **FAILS the run only on a QUIET box (factor < 1.05); on
a busy one it is ADVISORY** — a compile-heavy test slows by multiples of the contention factor
(measured: 12.3 s idle → 65.9 s at load 22, against a 1.2× scaled budget), so a scaled-only guard
would go red whenever a run is live. `tier_budget_guard_test.py` pins both halves and that the
guard may only ever ADD a failure, never clear one.

**The `static` budget tier (deletion pass K1 follow-up, 2026-10-02; owner: "checks that pass or fail
deterministically").** The 30 s unmarked budget is the wrong yardstick for a STATIC gate: the mypy gate
is 0.26 s warm and a worktree's first (COLD-cache) run read **32.6 s** (19.6 s on 2026-08-17; 9 s with
a private `MYPY_CACHE_DIR` on a quiet box), the enum-str gate ~24 s cold — so whether the routine gate
passed depended on whether a cache happened to be warm. A static gate DECLARES `pytestmark =
pytest.mark.static` (per file; the declared list is `tier_budget_guard_test._STATIC_GATES`, which fails
a gate that does not declare it) and is held to **its own base, `conftest._STATIC_BUDGET_BASE_S` =
180 s** (~5x the worst cold read), scaled by contention and enforced on a quiet box exactly like the
30 s one. It is a TIER, not an exemption: a gate that grew to minutes still overruns it, and unlike
`slow` the marker deselects nothing — `-m "not slow and not e2e"` still runs every gate. (The other
fix considered, exempting the gates from the budget outright, would have let one grow unnoticed.)
Over-budget lines print each test's own budget.

**The factor the guard reads is the WINDOWED meter, not the load average** (`src/utils/cpu_meter.py`,
`gen3_contention_meter_v2`, 2026-09-30). The old reading was `load1 / cpus` taken once at session
end, and that day every agent's routine gate went RED on the budget with 0 tests failed: load1 ~9-11
on 16 cpus read **1.00, "quiet"**, while the flagged tests ran 1.3-2.7x their quiet times. Two blind
spots — load1 is a 1-minute EMA sampled at one instant, and this box is **8 cores / 16 hardware
threads**, so past ~8 busy threads cores are SHARED (a CPU-bound thread runs **1.70-1.83x** slower
beside a busy sibling) with no run-queue wait at all, which Linux PSI `cpu some` cannot see either.
The meter diffs three kernel-integrated counters across a window:

| Counter | Gives | Term |
|---|---|---|
| `/proc/stat` per-cpu busy ticks | `U`, mean busy logical cpus | SMT: `g(U) = 1 + 0.75·min(1, 2(U−P)/U)` past `P` cores |
| OUR tasks' `/proc/<pid>/task/<tid>/schedstat` (box-wide `/proc/schedstat` when there is no self) | run-queue stretch `1 + wait/run` (does not saturate) | × the stretch's EXTERNAL share |
| `/proc/pressure/cpu` `some` total | stall share — REPORTED; the run-queue term only when schedstat is missing | `1/(1−some)` fallback |

The run-queue term reads OUR OWN tasks because the box-wide counter is not what a test feels: it read
1.06-1.23 with 5-8 of 16 cpus busy (one other agent's process queueing on itself), and once x11.1 at
PSI 1.7 %. `load1 / cpus` is the last resort (no `/proc/stat`), and every reading names its SOURCE. **The pytest
session's own process tree is subtracted** (and per test, that test's own xdist-worker subtree), so a
test that saturates the box by itself is still caught. The controller samples at session start, on
test-start events (≤ one per 2 s, ~3 ms each), at the end of every test over 30 s, and at session end
— no thread. **A run FAILS only if the SESSION and the flagged test's OWN WINDOW both read < 1.05**:
a session average can hide the burst that sat on the one long test. Each over-budget line prints its
window's reading; the summary prints the session's, with the old load1 reading beside it. A test
over 30 s but inside its contention-SCALED budget is never a verdict, but it is still NAMED in one
`tier budget:` line — on a busy box a slow test must not vanish from the report.

Calibration (2026-09-30, pure-Python probe, quiet 0.396 s, K busy `while 1: pass` workers, 6 s windows,
same window for every column):

| K | probe slowdown | OLD load1/cpus | PSI-only `1/(1−some)` | NEW |
|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | 1.03 | 1.00 | 1.00 | 1.01 |
| 8 | 1.92 | 1.00 | 1.00 | 1.52 |
| 10 | 1.98 | 1.00 | 1.04 | 1.77 |
| 12 | 2.01 | 1.00 | 1.19 | 2.05 |
| 16 | 2.16 | 1.00 | 1.24 | 2.11 |
| 24 | 3.51 | 1.00 | 2.51 | 2.94 |

PSI-only under-reads the SMT band and over-reads saturation (`1/(1−some)` = 8.5 vs a measured 5.65 at
K = 32). The new meter still under-reads the probe by up to ~25 % in the 8-core band, but it never
calls a slowed window quiet — the direction the enforcement decision needs. `cpu_meter_test.py` pins
the mapping (the incident case is a named test) and has one REAL test (`integration`, ~4 s: 12 busy
workers read contended, and read as SELF when they are ours). ⚠️ No real-process test can assert an
idle box reads quiet on a shared machine; that half is pinned with synthetic counters only.
`GEN3AI_TIMEOUT_SCALE` still forces the factor. `scale_timeout` / `ProgressDeadline` still read the
instantaneous load1 factor (`contention.py`) — **they are not on the new meter**.

### COMPOSITION gates — where a whole RUN is the unit under test

Some properties exist only in the JOINS between subsystems, and no leg-level test can see them: the
legs are exercised with fake sessions, hand-built shards and pre-recorded fixtures, so a defect in
the hand-off between two of them is invisible to every one of them at once. Those get a test that
launches the real entry point as a SUBPROCESS at smoke scale and asserts on the ARTIFACTS the run
leaves behind — never on "it did not crash".

**No composition gate exists right now.** The only one (`search_teacher_composition_test.py`, `gen3_search_teacher_composition_rust_v1`: >= 2 search-teacher cycles on `--use-bridge rust`, end to end) was DELETED with the search teacher (deletion pass L3, 2026-10-02). The rules below are the shape the next one follows; add its row here (gate, the composition it closes, tier and measured cost) when one lands.

**A composition gate is `slow` by DECLARATION, not by measurement.** A live training run normally shares this
box, so a duration recorded beside one is a note for planning, never a bound to assert against.

Three rules every composition gate here follows, each of them a project rule applied to a subprocess:

- **Every output path goes to the test's `tmp_path` — 🚨 NEVER under `models/`.** The run archive is
  not a scratch space; `train_rl_agent.py`'s `--run-dir` takes the temp dir. 🚨 **The archive is SEALED
  for every test** (2026-10-02, root `conftest.py` sets `GEN3AI_RUN_ARCHIVE_SEALED`): runs always land in
  the MAIN checkout's `models/` (`utils.paths.run_archive_dir`), so anything that creates or resolves a run
  dir — the trainer's `--run-name`, the launcher, `--dry-run`, a meter's default `--out` — REFUSES (a
  typed `RunArchiveError`) unless `$GEN3AI_MODELS_DIR` is set. Take the **`run_archive` fixture**
  (`$GEN3AI_MODELS_DIR` → `<tmp_path>/models`, created) and a forgetful test FAILS instead of writing the
  owner's real archive; real-archive READERS (`main_models_dir`) are untouched. To test "launched from a
  worktree", build a throwaway repo + `git worktree add` and point `utils.paths._archive_anchor` at it
  (`src/utils/run_archive_test.py`).
- **The child is bounded by a `ProgressDeadline` on its own log, not by a total-duration cap.**
  Contention stretches duration; only a real wedge stops output. A wedge is reported as
  **INCONCLUSIVE**, in wording distinct from a failed assertion and carrying
  `describe_contention()` — a timeout is never a semantic outcome.
- **A missing precondition FAILS, it never skips** — an unbuilt rust binary fails with the exact
  `cargo build` line, and a run that reaches "Training complete" having launched fewer than two
  cycles fails as NO-CYCLE rather than passing green on a run that did nothing.

**What the first one actually found, and it was not a crash** (history: that gate is deleted, see above). The search-teacher composition gate's
opening run produced no failed assertion; what it produced was a MEASUREMENT nobody had — the
candidate SELECTION ran inline in `_on_step` for **48 s over 9 traces and 350 s over the default
60-trace `scan_limit`** (measured 2026-09-08 over a real run's copied traces; the gate's own
smaller run read ~30 s / ~100 s), on the training step, every cycle, while the callback was documented
everywhere as "non-blocking (subprocess workers)". That is the argument for this shape of gate: a
leg-level test measures a leg's correctness, and only a whole run can tell you what a join COSTS.
Where a composition gate can cheaply record such a cost as a scalar, do —
a number in the run's own events survives the next person's assumptions better than a comment.

### PARITY tests on a policy: never on FRESH weights, and prove the check can fail (`gen3_fresh_parity_probe_v1`)

A **parity test** says two paths agree: compiled == eager, served == reference, diagnostics ON == OFF.
It is only as strong as the variation in what it compares. **A freshly built production policy is a
VACUOUS probe.** The pointer head's scorers are zero-init, so every legal log-prob on a row is
`-log(n_legal)` whatever the extractor did. The other zero-init projections output exactly 0, and on
the fresh policy 52 of 232 extractor parameters get zero gradient from a features-only loss.
**Measured** (M5 T2, 2026-09-29): an AOT miscompile read max|dlogp| **0.0 on fresh weights and
0.68 on real ones**. The rules:

1. **Perturb a fresh policy before a parity check.** Use `agents.model.parity_probe`:
   `perturb_(module)` or `perturbed_copy(module)` in a test, or `perturbed_parameters(module)` in a
   gate that must judge its own installed graph (restored bit-exactly, private RNG). The helpers
   already in use are `agents.inference.service.fixtures.perturbed_fresh_policy` and
   `extractor_compiles_test._build_production_extractor()`, which is perturbed by default
   (`fresh=True` opts out).
2. **Feed REAL rows, never zeros.** Use the committed `compile_parity_obs.npz` via
   `compile_parity_fixture.load_parity_rows`. An all-zero obs has no valid move seat. In
   `diagnostics_cadence_test`'s bit-identity check it left **106 of 254** parameters unmoved by the
   update, so "a diagnostic changed parameter k" could not fail for them. Real rows plus the
   perturbation leave 19.
3. **Guard the compared quantity, fail-closed.** `parity_probe.require_informative` raises
   `VacuousParityError` when a quantity's spread is not above the check's own bar.
   `compile_trainer.decision_verdicts` / `train_verdict` (and so the inference service's `judge`)
   apply it by default. `allow_vacuous=True` is reserved for a caller that has already judged the
   same graph on perturbed weights.
4. **Prove the test fails on revert**, as for any edge case. (`parity_probe_test` carried a
   pointer-only miscompile against the extractor-only gate — exact features and gradient, corrupt
   move cells only the pointer head reads — until that gate's deletion, K1 2026-10-02; the region
   gate's fresh-weights pass is pinned by `compile_regions_test`.)
5. **A GRADIENT parity check must reach every path, and be judged per parameter**
   (`gen3_gate_grad_coverage_v1`). A loss over the extractor's two feature outputs never reaches the
   stash that the pointer and aux heads read. On the perturbed production policy it left **65 of 254**
   policy parameters with zero gradient, so a backward-only miscompile there passed on any weights.
   The cure is a loss that IS the production loss: region R1's gate differentiates the micro-step's
   own loss over every policy parameter. (The extractor-only gate's probe loss, `gate_loss`, and its
   coverage guard were deleted with that gate, K1 2026-10-02.) A single GLOBAL cosine is not enough either: it is dominated by the largest gradients. Dropping
   the whole move-cell gradient left it at 1.0000, while the per-parameter relative error read 0.10.
   `compile_trainer`'s per-parameter rule is the one that bites.
   `compile_gate_probe_test` pins the per-parameter rule.

### A fixture that needs a SPECIFIC row to exist is keyed to the fresh-init stream (2026-10-15)

A test that builds a fresh network and needs one of its real rows to land somewhere particular — a flippable tie that
moves log pi, a decisive top-2 margin, a printed `max 0.0003` — is keyed to the **fresh-init stream**: any change that
adds or removes a construction-time RNG draw (legacy-deletion U3 deleted modules that were built and retired) moves
every such row. Four tests went red at once this way and each was found only by the sweep that ran the integration
tier (`consistency_test`'s flip-judge pair, `service_test`'s decisive-row gate, `tie_identity_integration_test`'s
planted-mismatch regex). The rules that fix the class (root `CLAUDE.md`: a test asserts its precondition and passes
or fails DETERMINISTICALLY):

- **Re-pick a (seed, parameter) pair by a scan and ASSERT the precondition in the fixture**, with a margin band to
  every decision boundary the fixture straddles (`consistency_test.FLIP_PERTURB_SEED` / `FLIP_EPS` /
  `FLIP_EPS_BAND`: seed 1 at epsilon 1e-2, the nearest margin 1.6e-3 from the epsilon, the largest flipped move 6.7e-3
  against a 1e-3 requirement). Record the scan in the fixture's comment so the next re-pick starts from it.
- **Derive a threshold from the judge, never retype it** (`service_test`: the row of the WIDEST top-2 margin, asserted
  past `10 * NEAR_TIE_BAND`, not "any row over a typed 1e-3" that sat inside the judge's own 2e-3 band).
- **Never regex the digits of a rounded measurement at its own rounding edge** (`_PLANTED_3E4`: a 3e-4 plant reads
  3e-4 +- the row's float residual and prints at 3 significant digits).
- **A test that walks an archive asserts every outcome exactly** (`ai_v12_intersection_test`: a config is refused
  with the pin tag iff `retired_lever_evidence` finds a legacy-deletion row on it, and migrates otherwise).

### Test file naming conventions

| Pattern | Requires | Marker |
|---|---|---|
| `*_test.py` | Nothing — pure unit tests with mocks | — |
| `*_integration_test.py` | An out-of-process dependency, no live server. **The name is historical and no longer implies the tier** — these split across `integration` (light), `sim` (bridge battles) and `browser` (headless chrome, ~19 s, routine since 2026-09-29). Read the file's `pytestmark`, not its name | `integration` and/or `sim` / `browser` / `slow` |
| `*_fuzz_test.py` | real battles with **no live server** — on the Rust core today (the env core's seeded rows, `utils.rust_env.fixture_battles`, or `core_events`); the Python in-process bridge runner they used to drive (`local_battle_runner`) is deleted (T27 P6 slice 6d-2) | none — run directly as scripts (no `test_*` funcs, so `pytest` imports but collects nothing) |
| `*_fuzz_e2e_test.py` | A **live Showdown server** — fuzz whose checks need real async-server timing (`effectiveness_fuzz_e2e_test`, the former example, was deleted with `poke_env_gaps/` in T27 P6) | run directly as scripts |
| `*_e2e_test.py` | A **live Showdown server** on localhost:8000 | `@pytest.mark.e2e` (scripts only, run directly) |
| `*_benchmark.py` | `deps/pokemon-showdown` bridge (no live server) — **performance profiling, not pass/fail**: plays a real battle in-process, then `cProfile`s a hot path | none — run directly as scripts (no `test_*` funcs → `pytest` collects nothing). Place in a dir with no stdlib-shadowing names (e.g. `training/`, not `observation/`) |

### Which command to run

| When | Command | Count (2026-08-23) · duration (2026-08-14) |
|---|---|---|
| **inner loop** — you want the fastest true/false | `-m "not slow and not e2e and not sim and not integration"` | 6570 tests, **127 s** (~56 s at `-n 4`) |
| **THE ROUTINE GATE** — before a commit | `-m "not slow and not e2e"` | 12,782 tests, **4 m 19 s at `-n 6`** on a quiet box (2026-10-01, BEFORE the 2026-10-19 re-tier; table below) |
| **before a `/gen3ai-ship`** | **THE SHIP GATE: `scripts/ops/ship_gate.sh run`** — the routine gate in the shape the box affords (rule 5b while a run is live OR the GPU is leased; § "The SHIP GATE" below); a TARGETED set only with high confidence (owner, 2026-10-05) — see "Targeted sets before a ship" below | 20,096 tests (2,442 in the static pre-check, 17,654 in the gate), **27.5 min** wall beside a live run and a busy box (2026-12-24; 19.0 min an hour later) |
| **in CI, or on demand** | `pytest src/` (everything) | 11,578 tests, **~47 m** serial (2026-09-29, nice 19, load ~3; the browser tier is ~19 s of it — the rest is corpus growth since 2026-08) |
| just the bridge | `-m sim` | ~100 s |
| just the browser views | `-m browser` | **~19 s** (2026-09-29) |
| **anything on the GPU** (a `GEN3AI_TEST_ALLOW_GPU=1` test, a cuda benchmark) | **Only under a GPU LEASE** the orchestrator granted you in your brief (owner, 2026-10-03: nobody blocks on the GPU). `scripts/ops/gpu_lease.sh acquire --owner <name>` (immediate typed refusal if leased or busy) prints `export GEN3AI_GPU_LEASE_TOKEN=<token>`; an agent's Bash tool keeps no exports between calls, so put `GEN3AI_GPU_LEASE_TOKEN=<token>` (or `--token-file F` once, which prints no token, + `GEN3AI_GPU_LEASE_TOKEN_FILE=F`) in front of each call; `release` when done. Then `scripts/ops/gpu_lock.sh <cmd>` — **never a bare `flock ~/.claude/jobs/gpu.lock`** — passes straight through on your token and runs WITHOUT queueing. Everyone else is refused AT ONCE: exit **6** `GpuLeased` (names the owner, holder pid, since when), exit **5** `GpuBusy` (a one-off holder), never a wait; `--wait` / `wait=True` (kernel-blocked, a lease appearing ends it) is for the orchestrator or a training launch. **An agent with no lease never sets `GEN3AI_TEST_ALLOW_GPU=1` and runs every test, gate and script with `CUDA_VISIBLE_DEVICES=""`** (GPU tests skip without the first, so the routine gate stays CPU-only; the second is because a "CPU-only" job can still create a CUDA context through an import or a default device, as one did during a leased window on 2026-10-15, and because it is what puts a `mem_cap.sh` job, the ship gate included, in a CPU LANE: the next row). The helper (`src/utils/gpu_lock.py`, `src/utils/gpu_lease.py`) also exports `GEN3AI_GPU_LOCK_HELD=<pid>`, so a command that takes the lock itself (`policy_spectrum truth --lock`) re-enters instead of deadlocking on its own ancestor (2026-09-30: 15 min at 0% CPU); a bare-`flock` ancestor raises `GpuLockSelfDeadlock` at once. **A wall timeout goes INSIDE the lock** — `scripts/ops/gpu_lock.sh timeout 3000 <cmd>`; a stale lease (dead holder, reused pid) is detected and cleared by `status` / `acquire` (validity is read from the holder's own `/proc/<pid>/fdinfo`, `procfs.holds_lock`, never from a `/proc/locks` listing: one read hands out a page at a time, a lock released between two pages makes it SKIP a live holder, and a valid lease once read as stale, 2026-11-09; the same rule holds for every lock here — the GPU lock, the gate slots, the heavy slots, the chain supervisor's — "who holds it / is it free" is `procfs.lock_holders`, which falls back to every process's `fdinfo` before it answers "nobody", and `src/lock_listing_gate_test.py` fails any other reader of the listing); a crashed owner's lease is ended by the orchestrator (`release --force`), or expires at `--max-hours` (default 12) / when `--watch-pid` dies. Tests: `src/utils/gpu_lease_test.py`, `src/utils/gpu_lock_test.py` | — |
| **any exploratory or one-off HEAVY job** (a trace, a benchmark, a measurement driver, anything that loads many checkpoints) | `scripts/ops/mem_cap.sh <GB> <cmd>` (Python: `utils.mem_cap`), bounded by **`--max-run-s <S>`** (`mem_cap.sh --max-run-s 3000 24 python …`: S seconds from the command's START, the slot wait never counted, exit 89), **never by a `timeout` OUTSIDE** (it counts the queue wait: § "A queued job: three rules" below). A stop signal that reaches the wrapper STOPS the job — SIGTERM forwarded, then `--term-grace` (default 60 s) later SIGKILL of everything left in the scope, a `setsid` worker included; `utils/mem_cap_test.py` runs real trees. It composes with `gpu_lock.sh` in either order. **A job whose `CUDA_VISIBLE_DEVICES` hides every GPU (empty or `-1`) runs in a CPU LANE** (`src/utils/cpu_lane.py`; `scripts/ops/cpu_lane.sh <cmd>` alone): a Landlock domain in which the kernel refuses every open of `/dev/nvidia*` and `/dev/dri`, to it and all its descendants, because the variable alone does not stop `torch.cuda.is_available()` or `nvidia-smi` from opening the driver. Pid, group, nice, cores, environment and exit status are the command's own; exit **84** = no lane, the command did not run; a job under `gpu_lock.sh` never gets one. Inside a lane `sudo` and `bwrap` do not work and the `/proc/<pid>/environ`, `fdinfo`, `maps` and `cwd` of a process OUTSIDE it are unreadable (`procfs.withheld`), so an ops check that reads them runs outside, and refuses inside: `rebuild_main_rust.sh`, the thin planner (`main.ops.archive_grooming.dryrun`), `tmp_sweep.py --apply`, `history_rewrite`'s worktree check. The job gets its OWN scope (`MemoryMax=<GB>G`, swap 0, `OOMPolicy=stop`) inside `gen3ai-heavy.slice` (aggregate cap, default 64 GB of 89) at `oom_score_adj` +500, so an overrun kills only that job (exit 86). 2026-09-30: three global OOM kills of a 74-82 GB python3 each tore down the whole tmux scope (Claude + every agent). **While a training run is live (an agent's own CPU-only smoke is not one: `core_split.training_runs`) OR the GPU is LEASED it also takes one of the box's HEAVY SLOTS, admitted by its `<GB>`** (§ "The heavy slots admit by MEMORY" below; rule 5b is keyed to the lease too, so a leased measurement window is not flooded by the jobs queued behind a run; a job already running under `gpu_lock` takes none, so the lease owner's cells never queue; `src/utils/heavy_slots.py`, 2026-10-19), waiting visibly in FIFO order per LANE (`--no-wait`: exit 87; **a job of at most 10 min declares itself with `--max-s <S>` and rides the SHORT LANE**, killed past S + 30 s: § "The short lane" below); the routine gate holds one itself and everything inside it re-enters; `$GEN3AI_BLOCKING=<why>` (the orchestrator's mark) bypasses; **hold a slot per BOUNDED CHUNK, never per run: <= 45 min, or an indivisible job's declared `--max-run-s` <= 2 h** (§ "A hold past a chunk is bounded" below; `--status` flags a holder past 60 min that nobody bounded as `LONG HOLD`, the holder is warned once, nothing is killed); `mem_cap.sh --status` shows holders, queue, bypassers; `gate_lock.sh` goes OUTSIDE `mem_cap.sh` (the other order is refused when the gate is busy: exit 5) | — |

```bash
# THE SHIP GATE — the routine gate below, in the shape the box affords (rule 5b when a run is live), one command:
scripts/ops/ship_gate.sh run              # --dry-run prints the resolved command; pytest options after --
# THE ROUTINE GATE — everything cheap, whatever it needs; -n 6 on a quiet box, under THE gate slot
# (one gate at a time).
export PYTHONPATH=$PYTHONPATH:src && scripts/ops/gate_lock.sh \
  /home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3 -m pytest src/ -m "not slow and not e2e" -q -n 6
# BESIDE A LIVE TRAINING RUN (rule 5b — the usual state): low priority on the agent cores, -n 3
nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" scripts/ops/gate_lock.sh \
  /home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3 -m pytest src/ -m "not slow and not e2e" -q -n 3
# Who holds the gate, since when, its ETA, and who is queued (no lock taken):
scripts/ops/gate_lock.sh --status            # --json for an agent deciding whether to wait
# THE STATIC TIER, fast form (no gate lock; the same tests as `-m static` without collecting the tree):
pytest $(python -m utils.static_gates --paths) -q -n 2
```

**The gate SEMAPHORE** (`scripts/ops/gate_lock.sh`, `src/utils/gate_lock.py`, 2026-09-30): at most
`GATE_SLOTS` = **1** routine gate at a time since 2026-10-01 (was 2; `$GEN3AI_GATE_SLOTS` overrides) —
the measurement is in "Routine-gate wall time" below. Seven concurrent `-n 2` gates
plus a compile inventory and a GPU benchmark put load ~36 on 8 cores / 16 threads; every gate crawled
(one COMMIT test ran 160.8 s against ~21 s quiet), budgets tripped, benchmarks were contaminated. N
`flock` slot files under `~/.claude/jobs/gate_slots/`: try each non-blocking, else block on one in the
kernel while re-trying the rest; a crashed holder's slot frees when it dies. Re-entrant like the GPU
lock (`GEN3AI_GATE_LOCK_HELD=<pid>:<slot>`, verified in that pid's own `fdinfo`: `procfs.holds_lock`); all slots held by
ancestors is `GateLockSelfDeadlock` (exit 3); the timeout is inside (`--timeout-s`, exit 4) and bounds the gate's own heavy-slot wait too. **No gate waits for a heavy slot while holding the gate lock** (the convoy, 2026-10-19/20: one gate idle on a 28 h job's slot blocked every gate for over an hour): the heavy slot is taken non-blocking after the gate slot, and a gate that finds none releases the gate slot, waits for a slot holding no lock (`heavy_slots.await_free_slot`) and queues for the gate again. Wait and
acquisition time go to stderr. When a `train_rl_agent.py --run-dir` process is live, every take prints
ONE line naming the run and the rule-5b shape — nice 19, `taskset -c` the agent cores (every cpu in neither
the trainer's affinity nor the active trainer list: `utils.core_split.agent_ids_beside`), `-n` = 0.5 x those cpus (`LEASED_WORKERS_PER_CPU`) — and what is wrong with
THIS gate's shape (nice < 19, cpus overlapping the trainer's) (`gate_lock.live_run_warning`, from
`core_split.training_runs`: an agent's CPU smoke is not a training run); it never changes the command.

**`--status` — who, since when, how long, who waits** (`src/utils/gate_lock_status.py`, 2026-10-12, after
agents queued behind a 2 h+ gate with only a pid to go on). Every holder writes `slot<i>.json` beside its
slot (pid, worktree, command, cpus, nice, `-n`, acquired-at) — trusted only while that pid holds the slot
(`procfs.LockTable`: its own `fdinfo` when the `/proc/locks` listing skips it); a holder from an older `gate_lock` falls back to `/proc` and says its time includes
its queue wait. Every release appends its wall and exit code to `history.jsonl`; the **ETA** is the median
wall of the last 7 finished ROUTINE gates of the SAME shape (`-n` on the same cpu count, exit 0/1) — no
comparable history, no number. It also prints the holder tree's CPU (average since acquisition, plus a 1 s
sample: a tree under 0.05 cores is flagged IDLE — a possible deadlock to `py-spy dump`, never a licence to
kill someone else's gate), OVERDUE past 1.5x the ETA, and every blocked taker with its wait (flock wakes
waiters in no guaranteed order, so the list is not a promise). `--json` for agents. The waiting log line
every 60 s carries the holder's age and ETA. The records only REPORT: the flock alone is the lock.

### The heavy slots admit by MEMORY (2026-11-09)

**Why.** The slots were a fixed count of 2 whatever the jobs needed, because memory cannot be shared by priority. Measured
on 2026-11-09 from `~/.claude/jobs/heavy_slots/events.jsonl` (2,817 releases over 5.2 days) and the `[mem_cap] done:` lines
of 14 days of job logs (25,177 capped jobs):

- **The queue cost more than the work**: by 12:17 on 11-09 the day's jobs had held slots for 17.5 h and waited 23.9 h for
  them (the whole log: 238 h held, 88 h waited). 11-04 and 11-05 ran one read at `GEN3AI_HEAVY_SLOTS=6` (11-14 h a day at 6
  jobs): 72-101 slot-hours a day, 0-3 h of waiting, no OOM.
- **Peaks are a fraction of the caps** (GiB; cap in brackets):

  | class | jobs | p50 | p95 | max |
  |---|---|---|---|---|
  | Kakuna / anchor play units (8-16; 12 today) | 22,270 | 2.2 | 2.4 | 3.4 |
  | pytest: the routine gate, slow-tier chunks (6-48; 24 for the gate) | 485 | 2.1 | 8.1 | 13.5 |
  | a read's S lane (12) | 77 | 1.8 | 2.1 | 2.4 |
  | rescores (8-24) | 17 | 1.6 | - | 14.9 |
  | bank builds (8-48) | 9 | 3.1 | - | 13.2 |
  | everything else (0.5-56) | 2,319 | 1.0 | 9.4 | 34.1 (a cap-48 profile) |

  No job passed its cap (the kernel enforces it: 4 jobs were OOM-killed at their OWN cap, alone); 6 of 25,177 peaked
  above 90 % of it. Since the 11-03 boot the journal shows no global OOM and none in `gen3ai-heavy.slice` (145 memcg
  kills, all inside the `mem_cap` tests' own slices); the slice peaked at 37.8 GiB.
- **The box**: 89.7 GiB, 62-67 GiB available with a run live. A training tree's summed RSS (over-counts shared pages;
  `~/.claude/jobs/x35/rss/`, 21 runs): median 14.5 GiB at its worst sample, 18.4 GiB the worst run.

**The rule** (`utils.heavy_admission`; taken in `utils.heavy_slots`). A job that DECLARES its cap (`mem_cap.sh <GB>`; the
routine gate through its own measured cap, `ship_gate.mem_cap_gb`: 16 at `-n 3`) takes a slot while all of these hold:

1. every job queued ahead of it would be admitted with it (FIFO per lane and the short lane's jumps are unchanged: nobody
   passes a queued job whose cap does not fit yet);
2. fewer than **4** slots are held (`heavy_admission.MAX_SLOTS`, the hard maximum on the count);
3. the caps of the running jobs plus its own are **<= min(the heavy slice's 64 GiB, MemTotal - 28 GiB) = 61.7 GiB** on this
   box, or nothing holds a slot (a job alone always runs). A holder counts for the larger of the cap it declared and the
   `memory.max` of the scopes it owns (read from the cgroup tree, so a job launched by older code counts too); a capped
   scope that holds NO slot (a BLOCKING or GPU-window job) counts as well.

The sum of caps bounds the sum of use, because each cap is a cgroup limit the kernel enforces. **The 28 GiB reserve** is
what the heavy jobs may never be promised: the worst training tree (18.4) + everything else on the box measured with a run
live (7.5: sessions, the page cache's floor, kernel slab) + 2 of margin. Four 12 GiB units fit (48), and the gate (16 at `-n 3`,
21 at `-n 6`) beside three of them (52, 57).

**Fail-safe: every unknown is the fixed count of 2**, never a guess: a job that declares no cap (a bare
`heavy_slot()` caller), an unreadable MemTotal or cgroup tree, a scope with no `memory.max`, a holder with neither a
declared cap nor a scope, a job without a cap queued ahead. `--status` names the rule in force and why.

**The switch back** (no restart; a queued job reads it at its next poll):

```bash
python -m utils.heavy_slots --admission count     # the fixed count of 2 again, for every job on this code
python -m utils.heavy_slots --admission memory    # back
```

It writes `ADMISSION` in the slot directory; `$GEN3AI_HEAVY_ADMISSION=count|memory` overrides it for one process tree.
An explicit `$GEN3AI_HEAVY_SLOTS=N` is still the fixed count of N with NO memory check (a read the owner gives the whole
box). Tune with `$GEN3AI_HEAVY_RESERVE_GB` / `$GEN3AI_HEAVY_MAX_SLOTS`; change the constants only with a new measurement.

**What it does not buy.** Memory was not the binding limit; the 3 agent cores are. With both slots held on 11-09 the 6
agent threads were 4.9 busy on average (20 min, 5 s samples) while the training run used 1.9 of its 10 (the trainer's per-phase profile, and the A/B that decides whether the boundary
between the two sets moves: [`core_split.md`](core_split.md)). Four jobs
mostly share the same cores: the queue wait becomes slower running, and the gain in work done is what the idle agent
threads allow (a 20-game raw unit took 22-30 s beside one other job, n = 6, and a median 35 s, p90 44 s, on the 6-slot days,
n = 1,113). **UNVERIFIED:**
the throughput at 4 is not measured; read it from `events.jsonl` after a few days. Each `slot` line now carries
`cap_gb` and `rule`, and each capped job a `capped` line with its `peak_gb` (the log keeps 8 MiB per file, was 1).

**Mixed versions.** A job on a pin from before this rule sees slots 0 and 1 and no budget; a capped job on this code
takes the highest free slot and reads the old job's cap from its scope, so the two meet in the flock and the cgroup tree.
An old-code job can still start past the budget (it checks nothing); the 64 GiB slice cap is the kernel's backstop.

**Play lanes stay in this pool.** A separate budget for Kakuna units was considered and rejected: the units are short-lane
jobs of 2.5-4 min sharing the same 3 cores, so a pool of their own would idle while the other queued. A lane's K is clamped
to `slot_count()`: 4 by memory, 2 in count mode (`designs/tools/reads.md`, its lanes section).

Tests: `src/utils/heavy_admission_test.py` (the rule on fakes), `src/utils/heavy_slots_admission_test.py` (real holders and
waiters on a faked 90 GiB box: the third and fourth job, the hard maximum, every fallback, FIFO, the switch back, the gate's cap).

### A queued job: three rules (2026-11-09)

`mem_cap.sh`, `gate_lock.sh` and `ship_gate.sh run` QUEUE (the heavy slots of the next section, 1 gate slot); a wait of
an hour is ordinary.

1. **Never put an outer `timeout` around a job that queues** (`timeout N scripts/ops/mem_cap.sh …`, `timeout N
   scripts/ops/ship_gate.sh run`). Its clock runs through the queue: on 2026-11-09 three agents' timeouts fired while
   their jobs still WAITED for a slot, after 25-120 min, killing them and losing their place; killing such a `timeout`
   to remove it kills the gate under it too. Bound the RUN instead: **`mem_cap.sh --max-run-s <S> <GB> <cmd>`** /
   **`ship_gate.sh run --max-run-s <S>`**. The clock is the supervisor's and starts when the command is spawned, after
   every queue (the heavy slot, and for the gate the gate lock); at S the job is stopped like a stop signal (SIGTERM,
   then SIGKILL of the whole scope after `--term-grace`), labelled `[mem_cap] RUN-TIME BOUND`, and exits **89** (a
   `run_timeout` line in `events.jsonl`). Its work is INCOMPLETE, never a red. No ceiling, any lane, and it binds with
   or without a slot of its own; with `--max-s` too the earlier deadline fires and names itself (88 or 89). The watcher
   an agent arms on the job's PID (`timeout 3300 bash -c "while [ -d /proc/<PID> ] …"`) bounds the WATCH, not the job.
2. **A job of at most 10 minutes declares `--max-s <S>`** and rides the short lane (next section): a targeted re-check
   in the long lane waited an hour behind 45-min chunks.
3. **Each agent writes its logs only under its OWN scratchpad subdirectory** (`<scratchpad>/<unit>/…`), never a shared
   name at the scratchpad root: one agent's `> scratchpad/ship_gate.log` truncated a log two others were writing.

Tests: `src/utils/mem_cap_test.py` (a real job stopped at its bound, exit 89; a job that queued LONGER than its bound
still runs to its own exit), `src/utils/heavy_slots_lane_test.py`, `src/utils/ship_gate_test.py` (the flag lands on the
innermost wrapper).

### A hold past a chunk is bounded (2026-11-17)

**The policy** (orchestrator 2026-10-20) was "hold a slot per BOUNDED CHUNK, <= 45 min, never per run", flagged at 60 min. It
could not be met by an INDIVISIBLE job (a slow-test file whose module fixture is the cost, one cross cell): the flag fired
on it every time and became noise. Measured (`events.jsonl`, 939 long-lane holds 2026-11-05..17): **4.8 % held > 45 min but
26.6 % of the long lane's slot-seconds; 1.9 % > 60 min (17.2 %); 0.6 % > 2 h (9.7 %: six jobs, the longest a 7.7 h cross)**. Chunking
was not the fix for the whole of it: the slow tier has no runner to chunk it (it is hand-bundled `pytest` files) and a cross driver is a
frozen measurement record. So the policy is now stated so that it is TRUE and checkable:

- **<= 45 min: chunk it.** A job that CAN be split into resumable pieces holds one slot per piece.
- **An indivisible job declares its hold and the supervisor ENFORCES it**: `mem_cap.sh --max-run-s S <GB> <cmd>` with `S` up to **2 h**
  (`heavy_slots.HOLD_BOUND_MAX_S`). The slot's record carries it (`run_bound_s`), `mem_cap.sh --status` shows `BOUND<=1h30m (20m00s left)`
  (the ETA of the jobs queued behind it), the `slot` event carries `bound_s`, and no `LONG HOLD` warning or flag fires: a declared budget that the
  supervisor kills at is true by construction (SIGTERM, then SIGKILL after `--term-grace`, exit 89). A bounded holder still running
  5 min past its bound is flagged `BOUND OVERDUE` (the enforcement failed).
- **What is flagged is the hold nobody bounded**: past 60 min with no `--max-run-s`, or one above 2 h (`LONG HOLD (policy: ...)`, one
  stderr line to the holder, which names the fix). Nothing is killed by the flag. Above 2 h it must be split.

`--max-run-s` is the bound agents already use for a gate or a chunk (the log's three `run_timeout` rows are 2,400-3,000 s); the change is
that the slot now KNOWS it. Pinned by `src/utils/heavy_slots_bound_test.py` (the flags, the record, the tag, the warning, the event).

### The short lane of the heavy slots (2026-10-23)

**Why.** Jobs of a few minutes waited 1-2 h behind 40-45-min research chunks in the 2-slot FIFO (the D1 corpus soak: 4 min of
work after 53 min of waiting; slow-test banking, G3 rechecks, the Kakuna 3-min units behind two 40-min S drivers).

**How an agent uses it.** Know your job's bound, declare it, and put it under the wrapper:

```bash
scripts/ops/mem_cap.sh --max-s 300 24 python -m main.<the 4-minute job>     # or GEN3AI_HEAVY_SLOT_MAX_S=300 in front
```

- `S` is a ceiling, `0 < S <= 600`; above it (or `--term-grace` above 60) is refused, exit 2. Declare the real bound plus
  slack, not 600 by habit: the hard timeout is **S + 30 s** (SIGTERM, then SIGKILL of the whole scope after the stop grace,
  so a job that defers SIGTERM is killed too); the worst-case slot hold is S + 30 + the grace (12 min at S = 600).
- **An overrun is killed and labelled**: stderr `[mem_cap] SHORT-LANE OVERRUN: ... re-queue it as a LONG job`, exit **88**, an
  `overrun` line in `~/.claude/jobs/heavy_slots/events.jsonl`. Its work is INCOMPLETE: re-run it WITHOUT `--max-s`, in bounded
  chunks (<= 45 min). A script that must survive one re-runs on 88.
- **What the lane buys**: a declared job queues in the short lane (FIFO among shorts) and a free slot goes to it ahead of a
  queued LONG job, at most **3 times per long job** (`heavy_slots.SHORT_JUMPS`; the count is kept in that long job's own ticket
  file, so a waiting gate or an old-code process is covered). The fourth short waits for that long job's turn, then the next
  long head starts fresh. FIFO inside each lane and BLOCKING are unchanged. `mem_cap.sh --status` shows each job's lane and
  the grant order.
- **When the deadline does NOT bind**: only a job that TOOK a slot is killed. A job that needs none (no run live, no lease),
  runs BLOCKING / under `gpu_lock`, or inside a slot holder (the ship gate's tests) is never cut, so an ambient
  `GEN3AI_HEAVY_SLOT_MAX_S` cannot kill a gate. The routine gate and `gate_lock` are always LONG.

**Where 3 and 600 s come from (measured 2026-10-23).** The queue logged nothing durable, so the numbers are read from the
`released heavy slot ... after N s` / `took heavy slot ... after waiting N s` stderr lines that agent transcripts kept
(10-20..23): **214 distinct releases and 32 distinct waits** (waiters only: the zero waits collapse when de-duplicated). Holds: median 271 s, p75 798, p90 1,521, max 12,948 (3.6 h);
**68 % of jobs held <= 600 s but they are only 18 % of the slot-seconds** (<= 300 s: 50 % of jobs, 5.5 % of slot-seconds), so
a 10-min lane absorbs two thirds of the jobs for under a fifth of the capacity. Waits (waiters only): median 2,054 s, p75
3,246, p90 6,877, max 7,626 (2.1 h); of 51 jobs whose wait and hold were both kept, 17 waited at all, the nine SHORT ones for
a median 2,961 s (49 min). A discrete-event simulation of two slots on the 214 measured holds (Poisson and bursty arrivals,
utilisation 0.7-0.9; FIFO matches the measured wait at 0.8: median 37 min) gave, at 0.8 (minutes, short p50 / p90, long mean):

| policy | short p50 | short p90 | long mean |
|---|---|---|---|
| FIFO (before) | 17 | 158 | 54 |
| K = 1 | 18 | **332 (worse)** | 40 |
| K = 2 | 10 | 130 | 57 |
| **K = 3** | **6.5** | **51** | **62 (+15 %)** |
| K = 4 | 5.5 | 34 | 63 |
| shorts first | 4.6 | 22 | 64 |

K must exceed the short:long arrival ratio (146:68 = 2.1) or the short lane fills faster than it drains (K = 1 is WORSE than
FIFO for shorts, K = 2 barely better); K = 3 is the smallest value that clearly helps and costs the long jobs ~12-15 % mean wait, and
its worst case per queued long job is 3 x (600 + 30 + 60) s = 34.5 min. The bursty variant (clusters of 1-4) gives the same
ranking (short p90 51 -> 26 min, long mean 18 -> 20 min at 0.8). **UNVERIFIED:** the simulation assumes every job <= 600 s
declares itself and the arrival process is Poisson / simple bursts; the real mix and rate are not measured. Re-tune from
`events.jsonl` (one `slot` line per release: lane, waited_s, held_s) once it has a few days, with `GEN3AI_SHORT_JUMPS` as the
knob. Tests: `src/utils/heavy_slots_lane_test.py` (ordering, the bound, real waiters, the deadline's reach),
`src/utils/mem_cap_test.py` (a real overrun is killed and labelled).

### The SHIP GATE — the routine gate in the shape the box affords (2026-10-19)

**One command before every `/gen3ai-ship`: `scripts/ops/ship_gate.sh run`** (`src/utils/ship_gate.py`;
`--dry-run` prints the resolved command, `--max-run-s S` bounds the run from pytest's start and is the ONLY bound to put
on it (never an outer `timeout`: § "A queued job: three rules"), extra pytest options go after `--`, no argument refuses). It RUNS
EVERYTHING the routine gate runs — `-m "not slow and not e2e"` over every root `pytest.ini` names in `testpaths` (`src/`, `tools/`,
the measurement records' own tests; `src/uncollected_tests_gate_test.py` fails on a test file outside them), the static gates included
(run first, once: the pre-check below) — and chooses only the SHAPE from the box: a live training run
(`utils.procfs.live_training_runs`) ⇒ rule 5b, `nice -n 19`, pinned to every cpu in neither the trainer's affinity
nor the active trainer list (`utils.core_split`, the ONE owner of both lists: [`core_split.md`](core_split.md)),
`-n` = 0.5 x those cpus (3 on the default split); no live run ⇒ `-n 6`, normal priority. **A live run that is AGENT
WORK is not a training run for the shape** (`core_split.split_runs`, 2026-11-09; the heavy slots, the gate lock's warning,
`kit live` and the arm chain's second-GO refusal read the same rule since 2026-11-10): its whole tree (launcher, trainer,
descendants, threads) sits inside the agent list by the owner's rule (`core_split.is_agent_work`), or its trainer was
started with `CUDA_VISIBLE_DEVICES` empty or `-1`. An agent's CPU smoke on the agent cores once read as a trainer
"pinned to EVERY cpu" and refused the gate for 25 min; the dry-run line names such a run. Always through `gate_lock.sh`
(one gate at a time) and `mem_cap.sh <cap>` (the measured cap, next paragraph), always with `CUDA_VISIBLE_DEVICES=""`. It never selects tests by the
change (owner, 2026-09-30); it is fast because the routine set was RE-TIERED by measured cost.

**Two checks run FIRST, before the gate lock or any slot of the gate's own.** (1) The bootstrap preflight (2026-11-16): a checkout that was never
bootstrapped (a fresh worktree: no Showdown `dist/` or `node_modules/`) is refused in milliseconds, exit 4, naming the command
(`scripts/bootstrap.sh --skip-env --no-rust --no-check` in a linked worktree: ~40 s, no env change, no Rust build; `./scripts/bootstrap.sh`
in the main checkout). It never runs bootstrap itself (that can build Rust). Before it, such a gate queued 20-40 min and failed only when pytest
started. The probe is `utils.checkout_deps`, the ONE definition the pytest session's own guard (root `conftest.py`, so the static tier
too) reads: file existence only, no network, no subprocess; `GEN3AI_SKIP_DEPS_GUARD=1` opts out of both; `--dry-run` does not check.
(2) **The static pre-check** (2026-11-17): the static tier (`python -m utils.static_gates --paths`: 30 gates, 2,284 tests) runs at `-n 2`
under the gate's own `-m` and rule 5b's shape, through `mem_cap.sh --max-s 300 3` (the short lane; no gate lock, the static tier takes none), and
**a red exits at once with its own output, never queued** (exit 1; exit 88 = it overran the short lane: incomplete, re-run). WHY: on the night of
11-16/17, 6 of 16 full gates exited 1 and re-queued, each after a ~15-min EXCLUSIVE turn at the gate lock, several on a failure this tier
catches in under a minute. **Measured: 50 s wall, peak 1.04 GB (cap 3)** at `-n 2` beside a live run (agent cores, nice 19). A green pre-check
lets the gate queue as before, and **the gate then skips exactly those files by path** (same `-m`, so what it skips is what just ran): the static
tests run ONCE, no duplication; the gate's pytest count falls by 2,284. The pre-check's seconds go to the gate lock in
`GEN3AI_SHIP_PRECHECK_S` and land in the gate's `events.jsonl` line as `precheck_s`, beside its two waits. Pinned by
`src/utils/ship_gate_test.py` (fake lock and slot state: a red never reaches the lock; a green does, with the ignores) and `src/deps_guard_test.py`.

**The gate's memory cap is MEASURED, not a habit** (2026-11-17). The heavy slots admit by the SUM OF DECLARED CAPS, and the gate declared
24 GB while it peaked at 5-10: 14 GB of promise nobody used, kept from the next job. `ship_gate.mem_cap_gb(n)` is 1.5 x the
measured peak at `n` xdist workers, rounded up (each worker imports and collects the whole suite, so the memory scales with
`-n`; the line is through the two maxima below):

| shape | measured peak (GiB) | cap |
|---|---|---|
| `-n 3`, rule 5b (beside a live run) | 64 gates, 2026-11-09..17: min 5.1, median 7.0, p90 8.4, **max 10.18** | **16** |
| `-n 6`, quiet | **max 13.57** over 66 `pytest` jobs capped at 24 that took no slot (a quiet gate takes none; **UNVERIFIED** that every one was a gate: it is taken as the bound it is) | **21** |

Source: the `capped` rows of `~/.claude/jobs/heavy_slots/events.jsonl` (`peak_gb`), joined by time to the gate's own `slot` rows
(`-n` read from their `cmd`). `-- -n 6` after the shape's `-n 3` is pytest's last `-n`, and the cap follows it
(`ship_gate.effective_workers`). The cap still KILLS an overrun (exit 86, "peak X of cap Y"), so a gate that outgrows it fails
LOUDLY: re-derive from the `capped` rows when a gate's peak passes the anchor (10.2 at `-n 3`). `utils/ship_gate_test.py`.
B1's `drive_look.sh` (and the kit copy `main.b1.fresh`) declares 24 for a CPU play unit that peaks 1.7: left alone, a frozen driver.
What the cap buys, measured on the night of 11-16/17 (8.8 h, 281 slot rows): all four slots were held 52 % of the time (the count of 4
binds first), and with fewer than four held a 24 GB gate did not fit by memory 25.4 % of the time, a 16 GB one 17.0 %; the night's jobs
declared 3,320 GB of caps for 659 GB of peaks (5x), the gate's share being the part this fixes. The first gate at the new cap
(`-n 3`): 17,536 passed, **peak 6.25 of 16 GB (39 %)**, 290 s at the gate lock, 0 s at the heavy slots.

**The gate's place in the queue** (2026-11-17). A gate waits for two things in a fixed order: the gate lock (one gate at a
time), then a heavy slot. It never HOLDS one while it waits for the other: it takes its slot non-blocking once it has the lock, and
a gate that finds none releases the lock and waits holding nothing (the convoy of 2026-10-19/20,
`heavy_slots_test.py`). What the order still cost was the AGE of its place: the heavy ticket was taken only after the lock was won, so a
gate that waited 30 min for the lock then queued for a slot BEHIND every long job that arrived meanwhile (two waits in a row, the
second from the back). It now parks its ticket AT ARRIVAL (`heavy_slots.park_ticket`): the ticket's age is the arrival order and its mtime is
backdated, so the queue reads it as NOT polling and skips it: nobody behind a gate blocked on the lock is held back (no counted slot, no
memory reserved), and the gate keeps its place for when it polls. Each gate now appends a `gate` line to `events.jsonl`
(`waited_gate_s`, `waited_heavy_s`, `cycles`, `cap_gb`, `bound_s`, `precheck_s`); before it NOTHING logged a gate's heavy wait (its `slot` line says
`waited_s` 0 by construction). **What it does not change:** on the night of 11-16/17 the gate lock ran back to back (8 of the 15 gaps
between 16 consecutive gates were under 2 min, 6 of them 0.0; each held 13-18 min, `gate_slots/history.jsonl`): most of a 23-53 min queue
is the one-gate-at-a-time policy itself (N gates ahead x 15 min), which is the measured policy (above) and stays. `src/utils/gate_queue_order_test.py` (real holders, fake slot state; fails on a revert).

**Measured beside a live training run** (rule 5b shape, `nice 19 taskset -c <the 5+3 agent cores> -n 3`, trainer on
<the 5+3 trainer cores>, other agents' nice-19 jobs and the maturity queue's SCHED_IDLE slots on the same agent cores; walls
are the gate-lock HELD time, queue wait excluded):

| tree | tests | Σ test time | wall |
|---|---|---|---|
| before (`c6a14d16`, the routine gate as it stood) | 12,416 | 19,830 s | **1 h 50 min 35 s** (4 failed, all pre-existing reds) |
| round 1: speed-mix fix + every test ≥ 20 s `slow` | 12,304 | 4,503 s | 25 min 38 s |
| round 2 (shipped): + every test ≥ 8 s `slow`, whole files where a module fixture moves | 12,021 | 2,656 s | **15 min 21 s** (2 failed: other units' reds, fixed on main by `98e73741`) |
| final (`b0f5dc13`, shipped): + two more moving-fixture files whole | 12,009 | — | **14 min 19 s**, green |

**The tiering rule (what `slow` means now).** A test is `slow` when its setup + call + teardown costs **≥ 8 s
in the ship-gate shape beside a live run** (≈ 2-3 s on a quiet box: the factor there is x2.7-x4.9 by the
windowed meter). Where a test's cost is a MODULE / CLASS / SESSION fixture's setup, marking only the first
test moves the setup onto the next one (round 1 moved `r1_graphed_route_test`'s 95 s fixture onto a 0.2 s
test, which then read 196 s), so such a file is marked `slow` WHOLE (`pytestmark`). Every mark carries its
measured cost in a `# ship gate (2026-10-19): N s beside a live run` comment. The 30 s quiet-box tier-budget
guard (above) stays as the backstop; this rule is tighter because the budget is the ship gate's WALL.
Static gates (`static`) are never `slow` — they run in every tier by definition.

**THE 8 s BAR is ENFORCED by the ship gate** (`src/utils/ship_bar.py`, wired in the root `conftest.py`; on when
`$GEN3AI_SHIP_BAR=1`, which `ship_gate.sh` sets; 2026-10-19, after new tests drifted over the line). Per routine
test, the SUM of setup + call + teardown on the xdist controller; exempt: `slow` / `e2e` / `benchmark`, `static`
and `@pytest.mark.linchpin` (the three LINCHPINS below carry it). The bar is stretched by the test's OWN window's
contention (the root conftest's meter): `8 s x max(1, factor / 2.7)` — 2.7 is the low end of the factor this
rule was measured at, so a busier box stretches the bar and a quiet box never shrinks it. **FAIL** (the session
exits 1, a `SHIP GATE 8 s BAR` section names it) at **>= 2.5x** the stretched bar (20 s at the reference
contention); **WARN** (named, never a verdict) between 1x and 2.5x; an unreadable window never fails. WHY 2.5x
(rule 8, 2026-10-19): the nominal line is 2x, with an **exclusion band of 25 %** (`FAIL_BAND`, so `FAIL_LINE` =
2 x 1.25) because a read within the noise of the line is a coin flip — `compile_cache_test::…[passing]` read
16.7 s against a 16.0 s line under heavy contention and failed a ship gate while its sibling case read 8.4 s
stretch-normalised. The 25 % is the contention meter's documented worst under-read (above) — it can make the
stretch 1.25x too small — checked against the day's logged ship-gate rows (18 WARN / FAIL reads, stretch-
normalised `total / max(1, factor / 2.7)`): the near-compliant tests read 8.0-11.3 s, a repeated test's own
spread 1.28x (`cpu_inductor_tile2d`) and 1.43x (`learner_gates` rollout-weights, 10.0 -> 14.3 s), the worst
compliant read 14.3 s = 1.8x the bar (x1.25 = 2.2x, under the 2.5x line) and the incident 16.7 s = 2.1x; the
genuinely mis-tiered tests read 22.1-56.5 s (2.8x-7x) and still FAIL. So a test that honours the rule cannot reach
the line through noise, and a test past it is mis-tiered whichever side of 20 s it lands. Pinned by
`ship_bar_test.py::test_a_read_just_over_the_nominal_fail_line_is_warn_and_a_clear_one_is_fail` (1.04x the
nominal line is WARN, clearly above is FAIL; fails on revert of the band). A warn-only list is how the tree drifted (nobody reads it). Every
test at or over half the bar is written to `~/.cache/gen3ai/ship_bar_last.json` (factor and verdict) for the
next calibration. Tests: `src/utils/ship_bar_test.py` (a child session over the real conftest).

**The bar attributes a fixture's cost by SCOPE** (2026-10-19, rule 8). pytest charges a module- / class- /
package- / session-scoped fixture's setup to the first test that asks for it and its teardown to the last, so a
per-test sum gave a verdict that depended on test order and the xdist split. The root conftest's
`pytest_fixture_setup` wrapper (`utils.ship_bar.ScopedTimer`) times every fixture wider than a function (setup,
and teardown via a pair of finalizer markers) and takes it OFF the test: a **function-scoped** fixture still
counts toward its test; a **wider** one is charged to its SCOPE OWNER (module; class / package for those scopes;
`(session)`) as ONE row per owner, the sum of its fixtures' setup + teardown (each fixture's MAX over xdist
workers, so a `--dist load` split of the module cannot change it), judged ONCE by the same bar and margins as a
test, over the seconds-weighted contention of the fixtures' own windows; an owner is exempt when the test that
carried the cost was (`slow` / `e2e` / ...). The section then names `<module> [module-scoped fixtures:
<name>/setup 21.9s, ...]`: the fix is the tiering rule's — mark the WHOLE file `slow`, or make the fixture
cheaper. Proof the verdict does not depend on distribution:
`ship_bar_test::test_a_module_fixtures_cost_is_the_modules_in_every_order_and_split` (child sessions in
definition order, reversed order and `-n 2 --dist load` name the same two rows; it fails on revert). Those child
sessions judge PLANTED time, never wall time: each planted file swaps pytest's clock and `ship_bar.now` for one that
moves only on its own `sleep`, and every session carries a real 0.3 s setup stall (over its 0.25 s bar) that must
change nothing (2026-11-09: a stall beside a busy box once named four instant tests).
**What scope cannot fix: a cost paid INSIDE a test body** (a lazy import, a lazy `cargo build`) is the test's by
construction. The ship gate therefore WARMS the Rust binaries before the first test
(`utils.ship_gate_warm`, called by the root conftest's `pytest_sessionstart` when `$GEN3AI_SHIP_WARM=1`, which
`ship_gate.sh` sets: inside the gate's own lock, heavy-job slot and niceness): on 2026-10-19
`live_side_test::test_a_bot_client_never_forfeits_and_reports_no_argmax` read 22.1 s at x2.42 although the file
has NO fixture and the test costs 2.2 s warm — `BotReader` resolves `bot_reader` with an incremental
`cargo build` in the test's own body, the first time on a moved tree. The warm-up covers the `lib` / `bin` / driver binaries, NOT the `cargo test --test ffi_reference_test` binary the proc file's `_record` compiles in a test body.
**A test never needs the RELEASE env core, and a missing build is never a skip.** In a pytest process both loaders
(`ffi.load`, `proc.ProcCore`) call `utils.rust_env.build.acquire_in_test_session`: the session's self-check build is
built on the spot, and the other profile is REFUSED on every box, so a leftover `target/release` never hides it
(2026-12-26: 14 `main.luck` tests failed only in a fresh worktree). Code that picks a build itself asks
`build.session_profile()`; a Rust binary comes from its `resolve_*_bin()`, which builds it or raises.

**LINCHPINS — kept routine at any cost** (each carries a `# LINCHPIN` comment; add one only with a reason a
whole-repo red must block every ship): `learner_golden_test::test_the_production_golden_is_the_bf16_update_…`
(the production update, bit for bit), `home_path_literal_gate_test::test_no_module_hardcodes_an_absolute_home_path` (a
`/home/…` literal makes a test skip forever everywhere else) and `env_files_test::test_every_third_party_import_is_declared_by_the_env_file`.
Each also carries `@pytest.mark.linchpin`, the 8 s bar's exemption.

**What moved, and why it is safe.** The re-tier moved ~500 test ids (~80 % of the routine gate's test time) to
`slow`: the h2h / eval / ladder PLAY files (module-fixture plays of 24-160 games each, the 2026-10-12
"one torch thread" table above), the production-learner compile gates (`compile_canary`, `compile_regions*`,
`r1_*`, ~25-70 s each), the inference-service slot gates, the real-subprocess integration reads, and every
test that STARTS AN EXTERNAL PROCESS of a third party (the Metamon peer smoke
`anchors_integration_test::test_one_capped_real_game_…` and `windowed_attention_integration_test`, which run
Metamon's own interpreter): no routine-gate test starts a Metamon peer. Their verdicts are BANKED by the slow
tier in `slow_tier_status.json`, and a recorded red fails the ship gate (§ "The SLOW-TIER LAST-KNOWN-STATUS
gate" below; on 2026-10-19 373 of the re-tiered ids were still UNBANKED — the slow-tier gate lists them as
"unrecorded" — and two `play_reveal_integration_test` FAIL rows measured at `b0f5dc13` were HELD pending a
bisect, orchestrator ruling; the bisect named T62 `bd3126e0` (X5's tau solved in float64: fp32-ulp margin / log-prob
bits, no action moved), an intended consequence, and `OFF_BITS` was re-recorded with that provenance). ⚠️ **The cost of the speed: a slow test that broke since its last banked run reads green here.**
So (a) a change to code a `slow` test covers runs THOSE tests too, chosen by judgment and named in the commit
body (e.g. a compile change ⇒ `pytest src/agents/model/compile_*_test.py -m slow`); (b) the slow tier needs a
cadence (it is ~hours beside a live run: the 2026-10-19 banking of the ~525 re-tiered ids banked 152 PASS in ~2 h at `-n 3` before it was stopped for the GPU-blocking work on the agent cores, and its long poles (the play files) run first beside a live run at `-n 3`) — the orchestrator's call, not a cron (owner, 2026-10-05).

**The one speed fix that was not a re-tier** (`belief_tables.build_species_speed_mix`): it accumulated with
~220,000 per-element `tensor[s, v] += w` calls — **~5 s of EVERY `DamageOperator` build** on a contended core
(17.7 s cold, ~1.5 s quiet), paid by every production-model test and every model build in production. It now
accumulates the same float64 adds in the same order in Python floats and builds the tensor once: bit-identical
(`belief_tables_test::test_the_speed_mix_is_bit_identical_to_the_per_element_tensor_reference`), 0.2 s warm.
`damage_op_test` alone went 460 s -> 57 s of test time.
The second pass (2026-10-20) did the same to the other belief-table builders (`build_species_cooccur_prior`,
`build_move_prior_logits`, `build_species_ev_prior` / `_nature_prior`, `build_item_prior`, `build_opp_spread_prior`,
and the speed mix's no-record fallback row, now built once per base Speed): Python floats for the float64 tables,
numpy float32 scalars for the float32 accumulators, one tensor build each. Warm, one quiet agent core, median of 5:
cooccur 225 -> 43 ms, move prior 146 -> 25 ms, EV prior 135 -> 12 ms, speed mix 234 -> 115 ms, nature prior 33 -> 9
ms, item prior 29 -> 9 ms, opp spread 31 -> 12 ms; a whole production `build_fresh_model` 1.52 -> 0.72 s warm and
3.2 -> 2.4 s cold (data load included), about twice that on a contended core. Every table is compared WHOLE with
`torch.equal` against the original per-element tensor code, kept verbatim in
`src/agents/model/belief_tables_identity_test.py`.

### Routine-gate wall time and the `-n` × gate_lock policy (measured 2026-09-30 / 10-01)

Every row is the FULL routine gate (`-m "not slow and not e2e"`) under `gate_lock.sh` + `mem_cap.sh`,
started only when the windowed meter read the box quiet (factor ≤ 1.05, ≤ 5 of 16 logical cpus busy
for 30 s, both gate slots free); the "session" column is that run's own window, its own process tree
subtracted from "others" but not from the SMT term (8 workers + their children on 8 cores read high by
themselves). Raw rows: `~/.cache/gen3ai/test_speed/runs/` (scratch, not committed).

| tree | `-n` | schedule | tests | wall | Σ test time | CPU user | session meter |
|---|---|---|---|---|---|---|---|
| `68a2f85b` (before) | 2 | xdist `load` | 12,580 | **626 s** | 1,211 s | — | 1.02 |
| `68a2f85b` (before) | 8 | xdist `load` | 12,580 | **438 s** (one worker busy 428 s, seven ~175 s) | 1,643 s | 1,918 s | 1.08 |
| `aff426f0` (scheduler only) | 8 | `load` / cost-ordered `loadfile` | 12,699 | 362 s / 320 s | 1,796 / 2,100 s | — | 1.30 / 1.61 |
| `940ce487` (after) | 2 | cost-ordered `loadfile` | 12,782 | 660 s | 1,284 s | — | 1.02 |
| `940ce487` | 4 | 〃 | 12,782 | 352 s | 1,355 s | 1,643 s | 1.01 |
| `940ce487` | **6** | 〃 | 12,782 | **259 s** | 1,477 s | 1,842 s | 1.15 |
| `940ce487` | 8 | 〃 | 12,782 | 241 s (all 8 workers end at +234 s) | 1,819 s | 2,208 s | 1.20 |
| `940ce487`, TWO gates at once | 4 + 4 | 〃 | 12,782 each | **691 s and 694 s each** | — | 3,613 / 3,653 s each | 1.74 |

**Policy: one gate at a time (`GATE_SLOTS` = 1) at `-n 6`.** Concurrency LOSES here: two `-n 4` gates
at once took 11.5 min each and burned 2.2× their solo CPU, so the second of two queued gates finishes
at ~8.6 min under one-at-a-time against 11.5 min side by side. `-n 6` is 93 % of `-n 8`'s speed for
83 % of its CPU and leaves ~2 cores for everything else; past it the gate is SMT-bound (Σ test time
rises 1,355 → 1,819 s from `-n 4` to `-n 8`). ⚠️ The numbers are for a box with NO training run;
with one live, use `-n 4` (gate_lock prints the warning) and re-measure.

**Where the time goes** (the `-n 2` profile, 2026-09-30): the top 1 % of tests (125) hold 68 % of
the test time, the top 5 % hold 93 %, the top 20 % hold 99 %; collection is ~4.5 s per worker and
session teardown ~5-10 s, so the gate is test bodies. An attribution run over the 45 heaviest files
put **45 %** of their time in waits on CHILD processes (rust binaries, node bridges, python
eval/replay children), 6 % in production-size policy construction and 4 % in fixed sleeps; the
heavy hitters are the M5 parity gates (`rust_eval/parity*`,
`rust_core_parity` — deleted in P6 slice 6c, `core_corpus_test` replaces it —, `bots_gate`), the (deleted, P6 slice 6d-1) `cf_producer`/`cf_audit` integration paths, the anchors smoke,
`extractor_compiles` (compile) and the two mypy-backed static gates on a COLD cache (~45 s on a fresh
worktree's first gate; since 2026-10-02 they sit in the `static` budget tier above, so that cost is
declared, not a flake). The fixes that shipped with this table: `3e766294` (a VACUOUS 30 s watchdog
test), `8dcc32ce` (a −20 s fix to a since-retired test module), `aff426f0` (the schedule), `2dcf59c3` (the compile pool),
`a49ddee7` (the anchors smoke), `940ce487` (the Lane H file split). What was profiled and NOT fixed is
in `TECH_DEBT_BACKLOG.md` §2(b).

**The xdist SCHEDULE — whole FILES, the most expensive first** (`gen3_cost_ordered_loadfile_v1`,
`src/utils/xdist_schedule.py`, 2026-09-30). `-n N` with no `--dist` of your own now means `--dist
loadfile` (the root conftest's `pytest_cmdline_main`, before xdist would make it `load` — NOT an
`addopts`, which is a usage error under `-p no:xdist`), and its `pytest_xdist_make_scheduler` hands
xdist a `LoadFileScheduling` whose work queue is ordered, once,
by each file's summed per-test durations, so the long poles start first and every worker pulls the
next file when it runs dry (LPT). Why: under xdist's default `--dist load` the routine gate at `-n 8`
took **437 s wall for 1,782 s of test time** — `load` hands each worker a CONTIGUOUS quarter-share
of the collection up front (~390 tests at `-n 8`) and never takes it back, and the `agents/training/rust_*`
parity gates (~400 s) sat in one worker's block: that worker was busy 426 s, the other seven idled after
~200 s. A FILE is the unit so module- and class-scoped fixtures (the Lane H gate's three ~40-70 s eval
runs) are built once — a file runs on one worker, back to back, exactly as it does serially.

The durations live in a per-USER table, `~/.cache/gen3ai/test_costs.json` (`$GEN3AI_TEST_COSTS`),
keyed by repo-relative node id so every worktree shares it; every session of THIS repo merges what it
measured at session end (flock + atomic replace; 60-day prune; a conftest copied into a test's temp
dir records nothing). 🚨 **The table ORDERS work and does nothing else**: the collection is untouched,
so a missing, stale or corrupt table runs the identical set of tests and costs only wall time — an
unreadable one is IGNORED and named in the session summary. `xdist_schedule_test.py` runs a real
`-n 2` child session per table state (good / missing / corrupt / stale) and asserts all seven planted
tests ran, and that the costly file starts first with the schedule on and cannot with it off.
`GEN3AI_COST_SCHEDULE=0` is plain `loadfile`; an explicit `--dist <mode>` always wins (a test whose
child session needs each test on its own worker passes `--dist load`, as `pytest_tmp_on_disk_test`
does). ⚠️ **Upstream `loadfile`/`loadscope` RE-RUN the test that crashed its worker** (the crashed unit is
re-queued with that test still pending, so a restarted worker runs it again until the restart budget
is spent — found when `slow_tier_status_interrupt_test`'s SIGTERM'd worker re-ran a 600 s sleeper);
the schedule overrides `remove_node` to report it once, as `load` does, and re-queue only the rest of
its file. Pinned by `xdist_schedule_test`'s planted SIGKILL, which fails on the upstream method.

**Do not use the old `-m "not integration and not e2e"`.** It is what let the obs-golden linchpin
rot on main three times: `integration` now spans a ~100x cost range, so excluding it throws away
cheap, high-value coverage (bridge battles, data parity, mechanics) to avoid the browser suite. Cut
on **`slow`** instead — that is the marker that means "expensive".

### Worktree imports — pytest puts THIS checkout's `src/` first; a direct `python` does not

*(Moved here from the root `CLAUDE.md`'s Python Environment section on 2026-10-09; the root keeps the rule.)*
`pip install -e .` names ONE absolute path — the main checkout's `src/` — so a worktree run with no `PYTHONPATH`
imports *main's* code, and every result is about a tree you did not edit. Since 2026-10-07 the root `conftest.py`
(`_put_this_checkouts_src_first`) puts THIS checkout's absolute `src/` at the front of `sys.path` AND of
`os.environ["PYTHONPATH"]`, so a pytest session, its xdist workers and every subprocess a test spawns import the tree
you edited with no export (a worktree agent's harness refuses `export PYTHONPATH=…`). It PREPENDS, so the launcher's
pin (which prepends ITS `src` in front) still wins; `src/packaging_gate_test.py` pins both halves
(`GEN3AI_SKIP_SRC_FIRST=1` opts out). **A direct `python <script>` / `python -m …` from the worktree root still
imports main's code without the export**: export it there, or run `python -m <module>` with `src/` as the cwd.

### The two STATIC gates (mypy + ruff) — default-on, in every tier

Static checking is enforced by **tests**, not by habit, because there is no CI on this box: the
routine suite is the only thing that runs on every change, so a check outside it is advisory and
rots. Both carry `static` (the budget tier above — they run even in the fast inner loop) and both are
~free warm:

| Gate | Runs | Scope | Measured |
|---|---|---|---|
| `src/agents/model/mypy_gate_test.py` | `python -m mypy` (**no path argument** — the scope comes from `mypy.ini`) | `src/agents/model` **+ `src/agents/observation` + `src/main/reads`**, per `mypy.ini`'s `files =` | **0.28 s warm**, 19.6 s cold (32.6 s on a loaded box, 2026-10-02) |
| `src/ruff_gate_test.py` | `ruff check src/agents src/main src/utils --select F,E9 --exclude src/rust_sim` | `agents/` + `main/` + `utils/` | **0.10 s** |

**A fresh checkout's mypy caches are SEEDED, not built cold** (`src/utils/mypy_cache_seed.py`,
2026-10-12). Both mypy-backed gates (this one and the enum-str gate) first copy the newest sibling
checkout's cache into an EMPTY one — a consistent snapshot (SQLite's backup API per `cache.<n>.db` shard
+ `quick_check`, staged then renamed; any failure = a cold run, never a red gate). It is safe because
mypy re-validates every entry against THIS checkout's source by content hash and options, and re-checks a
module whose dependency's interface changed: `mypy_cache_seed_test.py` pins, on a real mypy, that an
interface change made after the seed is still reported in the unchanged dependent. Measured on the agent
cores beside a live run (nice 19, `-n 2`): the static tier from empty caches **237 s cold -> 105 s seeded**
(87 s warm) — the enum-str gate is 185 s cold, the mypy gate 78 s. `GEN3AI_MYPY_CACHE_SEED=0` turns it off.
Never SHARE one cache dir: mypy rewrites entries with its checkout's paths and two checkouts thrash.

They are complementary, not overlapping: mypy is deep over a **declared short list** of packages
(`mypy.ini` sets `files = src/agents/model, src/agents/observation, src/main/reads, src/utils/disk_guard.py` with `follow_imports = silent`,
so the rest of the tree is read for types but not reported), while ruff is shallow over everything.
**Widening is a `mypy.ini` edit and the test follows it** — the gate invokes bare `python -m mypy`
with no path argument precisely so the config is the only scope declaration, and its
`_CHECKED_PACKAGES` assertion fails if `files =` is ever shrunk by accident. `--select F,E9` is
pyflakes + syntax errors only — findings that mean the code is **wrong**, never a style opinion, so
the gate cannot degrade into a formatting argument.

**A missing tool FAILS, it does not skip** (both are pinned in `environment_torch28.yml`) — a linter that
silently opts out reads exactly like a linter that found nothing. Opt out explicitly with
`GEN3AI_SKIP_MYPY_GATE=1` / `GEN3AI_SKIP_RUFF_GATE=1`.

**Known ruff findings are per-file entries in `ruff.toml`, never a blanket exclude**, and that file
keeps two categories apart: a PERMANENT one (the model package's declared re-export hubs, which
import names solely so other modules can import them back out) and a TEMPORARY handoff list of
ordinary dead code. The second was meant to shrink to nothing and **has** — it is CLOSED and holds
zero entries, so a new finding has nowhere to be parked: fix it at the source, or give it an inline
`# noqa: <code>` naming the reason. `features_extractor.py`'s file-wide `F401` is the only surviving
entry and it is PERMANENT (measured 2026-08-23: **73** findings without it — up from 33, because the
2026-08-23 class split turned the hub into pure re-export, so nearly every import there is now a name
another module reaches back out through). It is keyed to the HUB alone; the five siblings the class
split into inherit nothing and need nothing. `/gen3ai-ship` runs both gates before
staging (step 1c), so the ship path does not depend on whether the suite was run.

### The FILE-SIZE ratchet (`src/file_size_gate_test.py`) — the third static gate

**Under 1,000 lines is the TARGET for a core source file; under 2,000 is the STRONG bound.** The
gate encodes that asymmetry rather than flattening it: over 2,000 **hard-fails**, while the
1,000–2,000 band fails nobody and is **reported** (run with `-s` for the census — the pool the next
decomposition should come from). A target that fails the build is a bound; a target nothing ever
prints is a wish. Same scope as ruff, unmarked, **0.04 s**, `GEN3AI_SKIP_SIZE_GATE=1` opts out.

**Test files are EXEMPT when they exercise a single subject** — a fuzz test, or an `X_test.py` with
a source sibling named `X`. A long test that pins one module is that module's specification and
splitting it scatters the spec; a test that sprawls across six subsystems takes the same 2,000
bound. The criterion is the **NAME**, deliberately, because an import graph classifies almost every
test as cross-cutting. When it misfires, rename or split the test — do not park it in the allowlist.

🎉 **THE ALLOWLIST IS EMPTY — every source file in the tree is under the 2,000-line bound**
(2026-08-23). That is a MEASUREMENT, not a claim: a meta-test walks the real tree and fails if the
list and the set of oversized files disagree in *either* direction.

🚨 **A new entry is not a legal move, and there is nowhere to park an oversized file: decompose it.**
A decomposition takes one of two shapes — a package (`main/train/`, `prober/engine/`,
`instrumented_ppo/`), or a base-class CHAIN behind the same hub where a re-export hub already exists
(`features_extractor.py`, which keeps every `state_dict` key and every `inspect.signature` reader
byte-identical). A listed file may shrink freely but **fails if it grows ≥10%** past its recorded
count, and **fails when it drops back under 2,000 without being removed** — the list may only
shrink, because a stale entry misleads every reader after it.

**Keeping it empty is always-welcome piecemeal work** — no design doc, no coordination; the
1,000–2,000 census is where the next one comes from. The five original entries and how each was
paid off: `designs/research_state/claude_md_archive/file_size_paydown.md`.
### The CLAUDE.md FRESHNESS gate (`src/claude_md_freshness_gate_test.py`) — the fourth static gate

**Prose has no compiler, and a `CLAUDE.md` is loaded into every session and read as fact.** A path
that moved and a flag that was deleted do not merely go stale — they are *actively believed*, and
the believer then reports a false result or types a command that cannot launch. So the same two
things a scanner CAN check are checked, over every `CLAUDE.md` AND every other always-current doc (`designs/ARCHITECTURE.md`, `designs/endstate/*.md`, the `designs/ops/` SOPs + runbook + this chapter, `docs/*.md`, every owned `README.md`; the history trees and the seven `designs/<topic>/` build-log trees are NOT scanned yet, and a `data/*.ts` citation resolves in the Showdown submodule): **every repo-relative
path must exist**, and **every `--flag` must resolve in some parser in this tree**. Unmarked,
~10 s over the ~90 docs, opt out with `GEN3AI_SKIP_CLAUDE_MD_GATE=1`.

**Section pointers (a fifth check, same gate).** Any doc or code comment that writes `<file> § <section>`,
`<file> → "Title"` or `"Title" in <file>` must land on a section of that file; `utils.section_refs` holds the
forms and the rules (`python -m utils.section_refs` lists what dangles). A section that moved is cited at its new
home; a pointer into a source file is checked only for comment labels (`// L. …`) and quoted phrases.

The flag surface is an AST scan of `add_argument` literals (plus hand-rolled `sys.argv` flags)
across `src/`, `tools/`, the Rust binaries, the Node harness and `scripts/*.sh` — **not**
`build_parser()`, because importing the training parser alone costs 1.15 s across ~30 parsers and
because several entry points live in `__main__.py`, where an import once *started a training run*
(see `src/main/entry_point_guard_test.py`). It was validated against the live parser: of 588 live
options, every one the scan missed was an auto-generated `--no-` negation.

**A flag or path named deliberately as HISTORY goes in `designs/deleted_flags.md`** — DELETED,
DEMOTED off the CLI, or PROPOSED-but-unbuilt, each with the version, signature or date that made it
so. That list is a ratchet, not a bin: an uncited row fails, and a row whose flag returns to the
live surface fails too. External tools' flags (`pytest`, `ruff`, `pip`, `cargo`, `git`, chrome) live
in the test's own allowlist, **each named with its tool**, so it cannot quietly absorb one of ours.
The census behind it — what each big `CLAUDE.md` is made of and what size is right — is
`designs/research_state/claude_md_census_2026-09-06.md`.

**Two more checks ride in the same file** (audit U1, 2026-10-19; folded in so the static-gate count
the root pins does not move). **Every `python -m <module>` a `CLAUDE.md` names must be runnable**
(a `<module>.py`, or a package with a `__main__.py`, under `src/` or the repo root; third-party
tools in the test's `_EXTERNAL_MODULES`, each named with what it is). **Every instruction file
stays within its BYTE BUDGET**: the type caps of `designs/ops/instruction_docs_principles.md` §3,
or, for a file that was already over its type cap, its `grandfathered` entry in
`designs/ops/instruction_docs_budget.json`. A file may not grow past its cap; a grandfathered file
that shrinks more than 1,000 bytes below its entry fails until the entry is lowered to its size,
and one back within its type cap must leave the list (`utils.instruction_budget.check`; the census:
`python -m utils.instruction_budget`). A cap is never raised. `MEMORY.md` and `~/.claude/agents/`
are machine-local, outside git: checked only where they exist, and only against their cap. **The
cost:** while one sits at its cap, the next addition to it turns this gate red in EVERY worktree on
the box until its owner (the orchestrator) trims it; that is the ratchet working, never the diff
under test's fault (`GEN3AI_SKIP_USER_DOC_BUDGET=1` skips only that check, after reporting it).

### The POKE-ENV IMPORT ratchet (`src/poke_env_import_gate_test.py`) — a static gate, shrink-only (T27 / P0, 2026-10-06)

**END STATE (T27 P6, 2026-10-08): the allowlist is EMPTY (frozen counts 0 / 0) and the vendored fork `src/poke_env/` is DELETED** — nothing in `src/` / `tools/` / `scripts/` imports `poke_env`. The gate stays as the ratchet that keeps it so, beside `src/poke_env_absent_gate_test.py` (no `poke_env` package under the scanned roots, none in site-packages, neither env file installing one) and the whole-surface blocker test (§ below). The history of the ratchet follows.

**Why.** The owner's 2026-10-06 direction is to retire poke-env to ONE stack ("not maintain the dual stack": every
fact the Rust reader already reads is a second copy in the Python battle layer — the change amplification). The plan is
`designs/research_state/measurements/pokeenv_and_hotpath_survey_2026-10-06/README.md` §A4 (backlog `T27`, phases P0–P6);
this gate is P0 and makes progress a NUMBER that falls: the set of files that import `poke_env` may only shrink.

**The pieces.** `utils/poke_env_importers.py` is the scanner (an AST scan; one parse per file that mentions the package
at all, ~1.5 s over ~1,400 files) and its CLI; `designs/ops/poke_env_import_allowlist.txt` is the GENERATED list, frozen
at 2026-10-06 (171 entries: 74 non-test + 97 test; the gate's two `FROZEN_*_COUNT` constants are the CURRENT size: 167 after
the first shrink, the T27/P0 dead-code removal; 165 after P2, which retired `snapshot_ladder.py` and
`untaught_meter.py`; 138 after P1); the gate is `src/poke_env_import_gate_test.py`, `static`-tier, opt
out with `GEN3AI_SKIP_POKE_ENV_IMPORT_GATE=1`. The scanner's own shape tests are `src/utils/poke_env_importers_test.py`.

**What counts as an importer.** `import poke_env[.x]` / `from poke_env[.x] import …` at module level, inside a function
(LAZY) or under `if TYPE_CHECKING:`; and a literal poke-env module STRING handed to `import_module` / `__import__` /
`patch` / `monkeypatch.setattr` (so a test whose only contact is a patch target still counts). Scope is `src/`, `tools/`,
`scripts/` minus build dirs (the vendored fork `src/poke_env/` was pruned until it was deleted in P6; the scanner no longer prunes a `poke_env` directory, so a re-vendored copy reads as new importers); `designs/` measurement scripts are frozen history
and out of scope. Blind spots: a module name built at run time; shell `python -c "import poke_env"` (bootstrap's smoke).

**THE SHRINK RULE.**

* An importer NOT on the list FAILS. A listed file that NO LONGER imports FAILS too (it must leave the list in the
  commit that retires it — a stale entry would let the import return unnoticed).
* `FROZEN_NON_TEST_COUNT` / `FROZEN_TEST_COUNT` (two lines in the gate file) are the CEILING: the list holds exactly that
  many entries, so every shrink lowers them. **Raising a count, or adding a line, is not a legal move.** A file a build is
  genuinely FORCED to add (e.g. a new file in the Python encoder that Rust-parity work needs) is named, with the reason, in
  the commit body and decided by the owner; a green gate never waves it through.
* **To shrink:** retire the import, then `python -m utils.poke_env_importers --shrink` (drops the stale entries, rewrites
  the two constants, REFUSES if a live importer is unlisted). `python -m utils.poke_env_importers` prints the live
  inventory (scope per file: top / lazy / type_checking, and which poke-env modules it names); `--json` for a machine read.
  Parallel shrinkers conflict on the two constant lines at rebase — resolve by re-running `--shrink`.
* The ONE permanent entry is `PEER_PROCESS_PERMANENT` (`main/anchors/peer_scripts/metamon_side.py`): it runs in Metamon's
  interpreter against UPSTREAM poke-env 0.8.3.3 and is never imported by this repo. It is not on the list and is not
  counted. The end state is an empty list plus that file, and the fork deleted (P6).

**P1 (2026-10-07): the allowlist 165 -> 138 (50 non-test + 88 test), and the TRAINER's closure is poke-env-free — proved
by RUNNING, not by counting.** A count says which FILES name poke-env, not whether an entry point reaches one (before P1
`main.h2h` / `main.plateau` loaded 0 modules at import and 36 at run time). `utils/poke_env_blocker.py` makes
`import poke_env[.x]` raise AND records every attempt (an `ImportError` swallowed by a caller still lands in the
record; `GEN3AI_POKE_ENV_BLOCK_LOG` carries the record across child interpreters), and
`src/poke_env_free_entry_points_test.py` uses it: (1) a fresh interpreter imports the trainer, its parser (on the
production argv), `main.h2h`, `main.plateau`, the launcher, `checkargs` and the offline meters with the blocker
installed (routine tier); (2) the blocker's own teeth; (3) a real `main.h2h` edge on the Rust eval engine (`sim`);
(4) the CPU `--debug --steps 10000 --debug-eval --eval-freq 4000` smoke through `poke_env_blocker.main` (`slow`). The
owned seams that made it possible are `agents/enums.py` (the four value-enums, DEFINED there; the fork re-exported them until it was deleted),
`utils/showdown_id.py` (`to_id_str`), `utils/team_packing.py` (the paste <-> packed machinery),
`agents/training/eval_schedule.py` + `eval_quota.py` (the eval schedule, roster names and forensic quota) and
`main/train/matchup_setup.TRAIN_BOT_NAMES` (the training roster by name). A test that had to read the fork as an ORACLE
(identity pins, parity fuzzes) went in an already-listed file — `src/agents/enums_test.py` holds the P1 seam pins; since P6 deleted the fork its oracle values are FROZEN there, and the whole import surface is run under the blocker by `src/poke_env_free_entry_points_test.py::test_the_whole_import_surface_loads_with_poke_env_blocked`.

**P5 (2026-10-07): the allowlist 138 -> 136 (48 non-test + 88 test), and the PROBER runs poke-env-free.** The same test
file (5) builds a real Rust-eval core-trace run plus a current-architecture checkpoint and RUNS every JSON-CLI command and
the web app's views (FastAPI `TestClient`) with the blocker installed (`sim`); `PROBER_POKE_ENV_COMMANDS` is the closed
list of commands still on poke-env (`replay-counterfactual`, P6-blocking), and the test pins that exactly those are
blocked. The prober's poke-env ORACLE (the live recorder, the materializer) lived in the already-listed
`src/main/prober/core_trace_integration_test.py` until P6 slice 6d-1 (2026-10-08) deleted it; that file is core-only now. **P6 slice 1 (2026-10-07): the list is EMPTY** — `replay-counterfactual`
plays out on the Rust core (`gen3_cf_core_playout_v1`) and the test RUNS it with the blocker installed; the allowlist
went 135 -> 133 (`src/main/prober/replay.py`, `src/main/prober/session/counterfactual.py`).

### The SLOW-TIER LAST-KNOWN-STATUS gate (`src/slow_tier_status_gate_test.py`)

**The routine gate is `-m "not slow and not e2e"`, so a `slow` test is DESELECTED — and a
deselected test cannot fail.** A red one is therefore invisible until the next 31-minute full-suite
run, which happens at most once before a ship. Measured, not imagined: on **2026-09-07**
`tb_relevance_test::test_a_winprob_run_emits_no_noise_tag_and_every_live_tag` was red on main for a
day behind that marker, unrecorded in both the ledger and the backlog. It is the same shape as the
obs-golden linchpin riding main RED three separate times behind the old `-m "not integration"` cut —
one marker further out. **A gate that reads GREEN while a test is red is the GIGO class itself.**

So the tier that RUNS the slow tests writes its verdict, and the gate that runs on every commit
reads it:

* **Writer** — the root `conftest.py`. Every phase report of every `slow` test that actually RAN is
  folded into one verdict per test id and, **only when the session is told to bank** (below), merged into the
  artifact. It **merges, never replaces**: running one slow test does not erase the other rows, and two `xdist`
  workers finishing together cannot lose each other's results (an exclusive `flock` plus an atomic rename).
  Each verdict is **banked at that test's teardown**, not only at session finish: the slow tier is
  ~2 hours beside a live run, and a session interrupted at test 79 of 80 must not throw away 79
  verdicts. An artifact you only get by not pressing Ctrl-C is an artifact nobody will have.
  🚨 **THE UPDATE RULE: banking is a deliberate act, and an ordinary session NEVER writes the committed file**
  (`slow_tier_status.recording_target`, the one place that decides; 2026-11-16). The writer used to run in
  every session that executed a `slow` test, so a full `pytest src/` or a targeted re-run of a touched module's slow
  tests left `designs/ops/slow_tier_status.json` modified, dirtied every worktree it ran in, and rode into unrelated
  commits. Now:

  | the session has | its slow verdicts go to |
  |---|---|
  | `GEN3AI_SLOW_STATUS_FILE=<path>` | `<path>`, never the committed file (a GPU window's scratch file; `main.ops.gpu_fill_window merge-rows` folds it in) |
  | `GEN3AI_SLOW_STATUS_BANK=1` | the committed file: **the bank step**, for the commit that means to carry the rows |
  | neither (an ordinary session) | nowhere; the terminal summary says "N slow verdict(s) measured and NOT banked" |

  `record_results` takes no default path, so no caller can write the tracked file by omission. Bank from any worktree: a
  row's identity is NOT the worktree commit (below), so the ship's rebase cannot orphan it.
  `src/slow_tier_status_bank_test.py` pins each row of the table with a real child session in a fake checkout, and
  that the row is stamped `base` + `test_blob`; it fails on a revert of the conftest.
  🚨 **A ROW'S IDENTITY is `base` + `test_blob`; `commit` is provenance only** (2026-11-17). A row used to stamp the
  worktree HEAD it ran at, and `/gen3ai-ship`'s rebase rewrites that commit, so the stamp became a SHA on no branch of
  main: "not an ancestor", STALE forever (354 of 730 rows at 15 such commits on 11-16). Staleness is a COMMIT COUNT
  (the gate never compares a test's or the code's content), so the stamp has to be a position a rebase cannot move:
  `base` = `git merge-base HEAD main` at measurement time (`slow_tier_status.measurement_base`; ON main it is HEAD). Main
  only appends, so `base` is an ancestor of every later HEAD; the distance is counted from it, which keeps the commits
  main gained since the fork (unmeasured) and the worktree's own few (conservative) in the count. `test_blob` = the git
  blob id of the test FILE's working-tree bytes as it ran: a content identity that survives the rebase when the file is
  unchanged, and a row whose file differs from today's is stale however near its base is (it measured a different
  test). It does not cover the code the test exercises (the honest limitation, below). A remap of SHAs at ship time was
  rejected: it needs a hook in `/gen3ai-ship` and a patch-id match that fails when main touched the same files, where
  the fork point is a plain git answer. `src/utils/slow_tier_identity_test.py` runs a real worktree, rebase onto a moved
  main and fast-forward, and fails on a revert of each half.
  **Rows an older writer stamped** (only `commit`) are judged by it as before and counted "without an identity stamp" in
  the gate's census; `python -m utils.slow_tier_prune --adopt-stamps [--write]` fills `base` + `test_blob` from each row's
  own commit (`slow_tier_status.adopt_stamps`, no pytest run): the fork point of that commit on main and the file at that
  commit. A row is stamped only when git answers both; the rest (a commit git no longer has, a file not yet committed at
  its stamp) stay byte-for-byte and are listed, never re-stamped to a guess: re-measure them. The 11-17 run stamped 708 of
  730 rows (333 were non-ancestors) and left 22 (21 at one garbage-collected commit, 1 banked before its file was committed).
  🚨 **A PASS needs a CALL phase** (`slow_tier_status.settle`): a setup that succeeds classifies
  `pass`, so a test interrupted mid-call once banked as PASS at 0.0 s through the session-finish
  sweep (2026-09-24, a MILESTONE run stopped with SIGTERM). A test with no call report now banks
  `inconclusive`; `src/slow_tier_status_interrupt_test.py` interrupts a real session to pin it.
  🚨 **A SKIP never replaces a measurement** (`slow_tier_status.merge_row`): a skipped test did not
  run, so over a banked `pass` / `fail` / `inconclusive` the old row is KEPT — verdict, commit and
  `at` untouched, so staleness still ages the last real run — and gains `last_skipped_at` /
  `last_skipped_commit` / `last_skip_detail`. On 2026-09-29 a slow-tier run without
  `GEN3AI_TEST_ALLOW_GPU` overwrote seven banked GPU PASS rows with SKIP; over a FAIL the same
  replacement would have hidden a red. A skip banks as a row's status only where nothing measured
  is on file.
* **Artifact** — `designs/ops/slow_tier_status.json`, **committed**.
  A row is keyed by test id and the writer only merges, so a deleted, renamed or un-marked test leaves its row behind:
  `python -m utils.slow_tier_prune` lists them (exit 1) and `--write` removes them (`slow_tier_status.prune_rows`, same lock
  and atomic rename; a failed collection refuses and touches nothing). Run it after tiering or renaming slow tests.
  It drops only rows of tests no longer collected: a row of a STILL-collected test whose position (`base`, else the old
  `commit`) is not an ancestor of HEAD is a measurement that went stale, and only a re-measure
  (`GEN3AI_SLOW_STATUS_BANK=1 pytest <that test>`) replaces it. Deleting it would hide a red.
* **Reader** — `src/slow_tier_status_gate_test.py`, unmarked, in every tier, ~0.03 s plus one
  `git rev-list` per distinct recorded base and one `git hash-object` for every test file the rows name.

| class | meaning | gate |
|---|---|---|
| `fail` | the tier ran it and it failed | **FAILS the routine gate**, naming the test id and the commit it failed at |
| `inconclusive` | it failed with a TIMEOUT signature, **or it never finished a CALL phase** (Ctrl-C, a SIGTERM'd xdist worker — killed in flight) | reported — *a timeout is never a semantic outcome* |
| unrecorded | collected as `slow` this session, no row | reported — a new slow test is not a regression |
| stale | the row's test FILE differs from the one measured (`test_blob`), **or** its `base` is >25 commits behind HEAD, unknown or **not an ancestor of HEAD** (`slow_tier_status.git_distance` checks `merge-base --is-ancestor` first, because a bare `git rev-list sha..HEAD` count reads a side-branch commit as "N behind" and showed 74 of 680 rows fresh on 2026-11-09 when 0 were) | reported |

The three non-fatal classes are emitted as **warnings**, so they survive `-q` in the warnings
summary, plus a one-line census on `-s`.

**WHY ONLY A RECORDED RED IS FATAL.** Staleness is a statement about the *schedule*, not about the
code. Failing on it would make "nobody has run the tier for 25 commits" indistinguishable from "a
test is red" — precisely the conflation this gate exists to remove, and the same rule as *a TIMEOUT
is never a semantic outcome*. It would also breed a reflex `GEN3AI_SKIP_SLOW_STATUS_GATE=1`, which
costs the real signal too.

⚠️ **THE HONEST LIMITATION, stated rather than hidden: a slow test that broke SINCE the last
recorded run still reads `pass` here.** Nothing short of running the tier closes that. The staleness
report is what says how much a green is worth, and the full refresh is one command:

```bash
export PYTHONPATH=$PYTHONPATH:src && GEN3AI_SLOW_STATUS_BANK=1 "${GEN3AI_PYTHON:-/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3}" -m pytest src/ -m slow -q -n 2
```

A fresh worktree banks only after `scripts/bootstrap.sh --skip-env --with-rust --no-check` (with `--no-rust` the Rust-backed slow tests
fail with `FfiLoadError` and bank as reds). The 2026-12-24 run (708 rows, 0 red, about 3.7 h wall at -n 2-3 on the agent cores) fed `pytest <ids> -m slow
--dist loadfile` under `mem_cap.sh`; a file's long pole runs on ONE worker, so run a second lane beside it.

🚨 **A red slow test is FIXED or DECLARED — never left behind a stale PASS to keep the static tier green for others**
(`gen3_cpu_inductor_scalar_v1`, 2026-10-15). The post-U3 integration sweep found `compiled_first_update_test`'s CPU cell red since `ed58a3ad` and
did not record the red, because a recorded `fail` fails the static tier for every agent; the 2026-10-09 PASS then stayed
in the file for six days over a graph that no longer compiled — the "gate reads GREEN while a test is red" failure this
section exists to remove, chosen to spare other agents. The rule: (1) a verdict is recorded as MEASURED; the finder of a red
either **fixes it and banks the fix commit's PASS over the row** (`GEN3AI_SLOW_STATUS_BANK=1`; a unit of its own, dispatched at once — the red is
BLOCKING work, not a note), or **declares the configuration unsupported** — a typed refusal in the code path plus the test
id leaving the file or being parametrised away. (2) **A skip never replaces a banked `pass`** (`merge_row`, above), so
"declared not applicable" by a `skipif` alone does NOT clear a stale PASS; only a removed test id or a new measurement does.
(3) A red that cannot be fixed in the finder's unit is reported to the orchestrator as an UNRECORDED RED with its
bisect, never as "no findings". (4) A PASS whose last real measurement predates a change of the graph it exercises
(the CUDA twin of that test: 2026-10-04, before the end state) is STALE-ON-A-CHANGED-GRAPH: say so in the report and queue
its read for the next GPU window; do not describe it as verified.

**WHY THE ARTIFACT IS COMMITTED and not gitignored.** The worktree workflow decides it: a gitignored
file is per-worktree, and a fresh worktree — where essentially all work here happens — would have
none, so the gate would be dead exactly where it is needed. That is the `models/` failure mode
(`utils.paths.main_models_dir()` returns `None` in a worktree and every caller must turn it into a
skip); a gate that skips in every worktree is not a gate. Committed, it also puts a red slow test in
the **diff**, a second human-readable channel that costs nothing, and it keeps the pre-ship
full-suite run and the routine gate that follows it talking about the same measurements. The price
is a merge conflict when two branches both run the tier — the rows are keyed by test id, so the
resolution is always a **union** (keep both sides; where both edited one row, keep the newer `at`).

**WHY A MISSING FILE FAILS RATHER THAN WARNS.** The house rule for a gate is that a missing artifact
FAILS and never skips. Because the file is committed, "missing" cannot mean "fresh checkout" — it
means a bad rebase or a stray delete, which is worth stopping for. The message names both the
restore command and `GEN3AI_SKIP_SLOW_STATUS_GATE=1`, so it can never strand anyone. A file that is
*present but empty* fails the same way, with **NO SLOW-TIER STATUS RECORDED**: a gate reading zero
rows is reading nothing at all.

The recording side can be turned off on its own with `GEN3AI_SKIP_SLOW_STATUS_RECORD=1`, which beats a bank request
(a run whose verdict should not be banked even where `GEN3AI_SLOW_STATUS_BANK=1` is set: a deliberate experiment, a
starved box). The meta-tests in the gate
file plant each condition — a red, an inconclusive, an unrecorded, a stale row, an unknown commit,
a merge that must not truncate, a setup-only pass that must not bank green, a skip that must not
replace a banked verdict — so the gate's
behaviour is pinned rather than described. Contract: `src/utils/slow_tier_status.py`.

### The GPU slow tier (`main.ops.gpu_fill_window`, the `slow-gpu` window)

The CUDA-only `slow` tests skip in every CPU run, so their rows are banked only in a leased GPU window.

- **Which ids.** `cuda_slow_ids` collects `src -m slow` on the CPU and keeps each test whose collection-time skip
  reason names CUDA or the hidden GPU. It adds `RUNTIME_CUDA_IDS`, the tests that skip inside their body; a stale
  entry there is refused, never dropped. On 2026-10-29 that was 30 ids.
- **How they run.** The window runs one pytest process per node id, so one device-side assert cannot poison later
  verdicts as it did on 10-24. Each node gets its own bound, `node_timeout`: 3 x its banked duration, at least 600 s.
  The window runner wraps every step in `gpu_lock.sh mem_cap.sh 24 timeout`, under the chain's lease token.
- **It never HOLDs what follows it.** The window is `on_fail: continue`, with its own preempt marker
  (`NO_GO_SLOWGPU`), and sits last in its chain file. A failed preflight, a failed node or a budget overrun ends it
  DONE_FAILED and the chain hands off. Its budget is computed from the banked durations (`window_budget_min`).
- **Where the rows go.** `GEN3AI_SLOW_STATUS_FILE` points at a scratch file outside every checkout (an explicit target,
  so the window banks there without `GEN3AI_SLOW_STATUS_BANK`). The window's worktree is a clean scratch worktree, never main.
- **How they ship.** Afterwards, `python -m main.ops.gpu_fill_window merge-rows --rows <file> --into
  <worktree>/designs/ops/slow_tier_status.json` folds the rows in with the writer's own merge, so a skip never
  replaces a measurement. It refuses main's file. The worktree then ships through `/gen3ai-ship`.
- **A banked FAIL is shipped as measured.** It is then fixed or declared, as the rule above says.

### A FRESH compile cache per test process (root `conftest.py`; K3, `gen3_hermetic_compile_cache_v1`)

Every pytest process — the controller and each xdist worker — compiles into its OWN fresh dir
(`gen3ai_pytest_compile_<pid>_*`: `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`,
`GEN3AI_COMPILE_CACHE_DIR`) on the REAL DISK — `$GEN3AI_SCRATCH`, else `~/.cache/gen3ai/tmp`, never tmpfs
`/tmp`, resolved by the ONE helper `src/utils/scratch.py` that the pytest temp root uses too —
declared in `pytest_configure` and deleted at `pytest_unconfigure`; subprocesses a test spawns inherit
it. An inherited value is OVERWRITTEN on purpose: no test reads an artifact another run, pin or torch
env wrote (the 2026-09-29 K1b fault was a donated-buffer backward served from the box-wide cache).
Benchmarks and every other process that compiles without a declared cache get a fresh PRIVATE one,
deleted by its creator at exit (`agents.model.compile_cache.ensure_hermetic_cache`); to measure a WARM
start, export the variables yourself. Every such dir carries its creator's PID and is SWEPT by the next
declaration once that PID is dead (a SIGKILLed session leaks only until then — `/tmp` is tmpfs, and
on 2026-09-30 it ran out of INODES). Consequence: a session's first compile of each graph is COLD, so
the production extractor's CPU codegen tests are `slow`, and a compile-path change runs the compile
files' `slow` tier under torch 2.8 (`gen3ai_torch28`, the default) before shipping — the
both-torches rule was RETIRED 2026-09-30 (`designs/training/compile_flags.md`).
`compile_cache_test.py` pins all of it; the full rule is `designs/training/compile_flags.md`
"The HERMETIC per-run compile cache". The SHARED compile cache a clean-checkout TRAINING RUN uses
(`gen3_shared_compile_cache_v1`, 2026-10-10) is OFF for every test: the root `conftest.py` sets
`GEN3AI_SHARED_COMPILE_CACHE=0` at import (every subprocess inherits it), so a trainer a test starts
never reads or writes `~/.cache/gen3ai/compile_shared/`; `compile_cache_shared_test.py` turns it back
on against its own `tmp_path` root.

### Inductor's COMPILE-WORKER POOL is shut down after each module (root `conftest.py`, `gen3_test_compile_pool_teardown_v1`)

One CPU Inductor compile starts `torch._inductor.async_compile`'s pool — a `compile_worker
--workers=16` child plus 16 forked workers (17 processes, **0.34 GB PSS**, 4.46 GB summed RSS; measured
2026-09-30, torch 2.5.1, `compile_threads` = this box's 16 logical cpus) — and it lived for the rest of
the process. Under xdist every worker that ever compiled kept one for the whole session; it was the
root cause of the BIG-RSS gate failures (`ed5945a9` made those tests immune, not the pool gone). The
root conftest's `pytest_runtest_teardown` now calls `shutdown_compile_workers()` after the LAST test of
each module in the process (0.37 s; the next compiling module restarts the pool, it does not
recompile). `compile_threads` itself is untouched — the compile path tested is production's.
`src/utils/compile_pool_teardown_test.py` runs the real conftest over a compiling module and a
checking one, and the check FAILS with `GEN3AI_KEEP_COMPILE_POOL=1` (the escape hatch). ⚠️ Read child
command lines from `/proc/<pid>/cmdline`, not `ps -o args`: off a tty ps cuts `args` at 80 columns,
which drops `compile_worker` — the first version of that check read no pool where there was one.

### The TORCH GLOBAL-STATE guard (root `conftest.py` + `src/utils/torch_state_guard.py`)

`gen3_torch_state_guard_v1`. **A test that leaves process-global torch/numeric state changed FAILS**,
naming the global, its before → after values and the test. Why it exists (Lane E, `c256dd95`,
F-LJ-6): a harness called `torch.set_num_threads(4)` and never restored it. The NEXT test in the
process then built fresh policy weights at a different intra-op thread count. 94 of 721 tensors moved
by up to 7.5e-6, an exact-tie argmax flipped, and a compiled-vs-eager parity test failed only when
it ran AFTER other tests. A leaked global makes test ORDER an input. Under xdist it also makes the
worker's scheduling an input, so the same commit reads green or red depending on how the items were
distributed.

**The declared list is `DECLARED` in `src/utils/torch_state_guard.py`, and nowhere else.** It holds
these globals:
- the intra-op and inter-op thread counts, fp32 matmul precision, default dtype and default device
- deterministic-algorithms mode and its warn-only flag
- grad, inference and anomaly mode
- cuda-matmul TF32 and reduced-precision reductions; cudnn TF32, benchmark, deterministic and
  enabled; mkldnn enabled
- every key of the dynamo, inductor, functorch and `torch.compiler` configs
- the compiler stance, the dynamo compile-callback counts, and the `compile_control` singleton
  (installed, locked)
- `numpy.geterr()`

**The library half for FRESH WEIGHTS:** `single_thread_build()` (same module; `torch_globals(num_threads=1)`) is THE context manager every site that creates and initialises new parameters builds inside — SB3's orthogonal re-init is a thread-count-dependent LAPACK QR, so the same seed gives different bytes at a different count (`gen3_single_thread_init_v1`, `designs/training/learner_gates.md`). Never write a second copy.

A row is read only when its module is already imported, so the guard never imports a subsystem to
inspect it. The exception is `torch`, which it imports once per process so the core rows always
have a "before". A module first imported INSIDE a window is compared against its import-time
default. That default was measured equal to the live values right after import on 2.5.1 and 2.8.0,
and `torch_state_guard_test` re-checks it.

**Three windows, because a leak can be made in three places:**

| window | where | catches | reported as |
|---|---|---|---|
| TEST | the autouse fixture `_torch_global_state_guard` | the body plus its function-scoped fixtures | ERROR at teardown of that test |
| MODULE | `pytest_runtest_setup` / `pytest_runtest_teardown` wrappers, from before a module's first test to after its last test's teardown | a `scope="module"` or class-scoped fixture that never restores. These set up BEFORE any function fixture, so the TEST window cannot see them | ERROR at teardown of the module's last test, naming the module |
| COLLECTION | a `pytest_make_collect_report` wrapper around every collector | a module-level statement, or a `conftest.py` load. Both happen before any test runs | a collection error naming the file |

**The guard NEVER restores the value, and it has NO allowlist.** Restoring would hide the leak, and
an allowlist is where leaks go to live (the file-size gate's allowlist is empty on the same
principle). Fix the leak at its source with one of these idioms:
- `try/finally`
- `utils.torch_state_guard.torch_globals(num_threads=…, float32_matmul_precision=…, allow_tf32=…)`,
  which restores all four globals. A module-scoped pin puts it inside a yield fixture.
- the root conftest's `restore_torch_globals` fixture, for a body that sets them itself (a CLI
  `main()` run in-process)
- `@utils.torch_state_guard.restores_torch_globals` on a LIBRARY function that sets them for its own
  work (`untaught_meter.play_cells`, `harvest.score_candidates`; `human_agreement.run` was deleted in P6 slice 6c), so every
  caller gets its own back — not on a function returning a lazy iterator. A loader whose settings
  must outlive it sets NOTHING and gives its callers a scope instead
  (`policy_spectrum.reader.inference_globals`). Pinned by `src/main/torch_globals_restore_test.py`.
- `torch._dynamo.config.patch(...)`
- an autouse fixture that uninstalls what the test installed. `compile_trainer_test` resets the
  `CompileControl` singleton only when the test itself created it, so an earlier leak is never
  masked.

`GEN3AI_SKIP_TORCH_STATE_GUARD=1` switches the whole guard off. When `utils.torch_state_guard`
cannot be imported, the session is REFUSED rather than run unguarded. A subprocess that copies the
conftest therefore needs an ABSOLUTE `src` on `PYTHONPATH` (see `deps_guard_test`).

**Cost.** A snapshot takes about 2 µs with only torch imported, and about 40 µs on 2.5.1 (about
72 µs on 2.8.0) with every config module imported. Wall time was measured over 3,000 trivial tests
under the real conftest, 2026-09-30, beside a running routine gate: **about 0.15 ms per test** with
torch alone and **about 0.12 ms** with the configs imported. Most of that is pytest's cost for one
more generator fixture, not the snapshot. Over the routine gate's ~12k tests it adds about 1.5 s
of serial time.

⚠️ **What it cannot see.**
1. **The global RNGs.** Every test consumes them, so a before/after diff has no meaning. A test that
   relies on an earlier test's seed is the READER's bug: seed your own generator.
2. **A "leak" that writes the value already there.** The conftest pins `OMP_NUM_THREADS=1`, so
   torch's default is 1 thread and a stray `set_num_threads(1)` changes nothing in the suite. It
   becomes a leak only under `GEN3AI_TEST_ALLOW_THREADS=1`. **Run the routine gate under that
   variable after touching thread handling**: it is how the masked sites surface. For example:
   `GEN3AI_TEST_ALLOW_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 pytest src/ -m "not slow and not
   e2e" -n 2`. Its first run (2026-09-30) found two things the 1-thread default had hidden:
   - one more `cf_audit.main` leak (that module is deleted, P6 slice 6d-1)
   - `forward_guard_test`, which compared a control forward taken at the default thread count
     against forwards run at 1 thread, and so passed only while the default was 1
3. **An in-place mutation nested more than one container deep** in a config value.

Revert-proof: `src/utils/torch_state_guard_test.py` copies the root conftest verbatim beside planted
leaks (a body, a module fixture, an import, and a dynamo key), runs it in a subprocess, and asserts
each one fails in its own window while the restoring idioms pass. It was verified by removing each
window in turn: every removal fails exactly the test for that window.

**The tie rule that goes with it.** Lane E's root cause was the leak, but what the leak exposed was
an EXACT tie. Real policies produce exact and near ties between their top two actions. So a
cross-path comparison of the greedy action (compiled vs eager, served vs reference, rust vs python)
asserts equality only where the reference's top-2 margin exceeds a DECLARED bound. That bound is 2×
the path's |Δ log-prob| bar in the (since-deleted) `rust_env_opponents_parity.judge_flips`, and `_TIE_BAND` in T2's
`inference/service/parity.judge`. Strict argmax equality with no margin is a flake waiting for a
tie.

### The REWARD GOLDEN — DELETED (T27 P6 slice 6d-2)

`reward_golden_test.py` + `reward_golden.json` held the Python reward stream bit for bit over 30 real bridge battles
(5 battles × 6 compositions, sha256 `9463dc24…`); they went with the Python reward manager and the bridge runner they
played through. The reward is the Rust env core's terminal, pinned by its episode tests (`src/rust_env`) and
`utils/rust_env/episode_test.py`; the terminal RULE is `reward_config.terminal_breakdown` (`critic_mode_test` folds the
four terminal boards through it).

### The LEARNER GOLDEN (`src/agents/training/learner_golden_test.py`) — unmarked, ~3 s

What ONE PPO update computes (K9(a), M5 Lane K): a production-surface learner rebuilt from a fixed seed
runs one eager fp32 `train()` on a committed 64-row real buffer (`learner_golden_buffer.npz`, 65 KB);
the post-update parameter BYTES and every logged loss are compared EXACTLY against
`learner_golden.json`, KEYED BY `torch.__version__` (the init is identical across torch builds, the
update is not — each interpreter has its own entry and a missing one FAILS). A mismatch names the losses
and parameter groups that moved. It never records; an INTENDED change is re-recorded under every
interpreter with an entry, with a reason that lands in the file's history:

```bash
export PYTHONPATH=$PYTHONPATH:src && python3 -m agents.training.learner_golden record --reason "..."
```

Detail — what is pinned, why exact bytes, the scope limits: `designs/training/learner_gates.md`.

### Unit tests only (the fast inner loop)
```bash
export PYTHONPATH=$PYTHONPATH:src && /home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3 -m pytest src/ -m "not slow and not e2e and not sim and not integration" -q
```

**Add `-n 2` — it is ~1.8x faster** and costs the box only two cores, which matters because a
training run normally shares this machine. `pytest-xdist` is in `environment_torch28.yml`.

```bash
export PYTHONPATH=$PYTHONPATH:src && /home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3 -m pytest src/ -m "not integration and not e2e" -q -n 2
```

Measured 2026-08-14, 16-core box, whole unit suite, same 4527 passed. **The two columns are not
comparable to each other** — a benchmark on this box is meaningless while a production run shares
it, so the idle and under-load figures are reported separately rather than blended:

| | idle box | beside a live training run |
|---|---|---|
| serial | 147 s | 160-168 s |
| **`-n 2`** | — | **90.4 / 90.9 s** |
| `-n 4` | 56 s | 72.1 / 73.9 s |
| `-n 8` / `-n 12` / `-n 16` | 59 / 57 / 59 s | — |

`-n 4` is the floor: past it the wall is one long-pole file (the `torch.compile` gates), so more
workers buy nothing. Under real conditions `-n 4` saves only ~17 s over `-n 2` while taking twice
the cores from the run — hence `-n 2` as the default and `-n 4` when the box is yours. Use plain
serial when you need `-s`, a debugger, or a readable single failure.

> ⚠️ **The parallel speedup depends entirely on BLAS thread pinning, and the root `conftest.py` now
> does it for you** (`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`; escape hatch
> `GEN3AI_TEST_ALLOW_THREADS=1`). Unpinned, `-n 8` measured **389 s — 6.5x SLOWER than pinned
> serial**, with `user` time at 68 min vs 3 min: N workers x 16 BLAS threads on 16 cores thrashes the
> box. It is the same ~38x cliff `src/main/thread_pinning_test.py` defends for env workers. Without
> the conftest pin, anyone trying `-n auto` would measure a slowdown and conclude parallelism does
> not work here.

### One torch thread for the CPU plays (2026-10-12)

The tests that play REAL games on the eval engine on the CPU (`main/h2h/play_*_integration_test.py`,
`main/h2h/plateau_integration_test.py`, `agents/training/snapshot_ladder_rust_integration_test.py`,
`untaught_rust_integration_test.py`, `eval_sentinel_greedy_test.py`, `main/ops/eval_trace_gen_integration_test.py`)
run their eager forward at **ONE intra-op torch thread** (`torch_threads=1`; they had 2, the sentinel test the
offline default 4). The conftest's `OMP_NUM_THREADS=1` pin above does NOT reach them: the engine calls
`torch.set_num_threads(compute.torch_threads)` itself. The slow `--debug` smoke
(`main/train/debug_shape_smoke_integration_test.py`) spawns the TRAINER and pins it the same way, by environment
(`debug_shape.SMOKE_THREAD_ENV`: `OMP` / `MKL` / `OPENBLAS` threads = 1, so it is slow, not hung-looking, beside a
live run); `debug_shape_test.py` pins that the spawn env carries it. That smoke also runs under the STRICT
metric-producer guard (`designs/training/telemetry_scalars.md` "ONE producer per key").

**Why.** The forward is the production policy at an 8-row bucket, eager: hundreds of small ops per decision, and at
2 threads each one is an OpenMP fork / join. On a busy box (the 3 agent cores beside a live run) the main thread
then waits at the barrier for a descheduled worker: py-spy (`--native`, 50 Hz) of the reveal file at 2 threads put
97.6 % of its samples in the forward and **~75 % of ALL samples inside libgomp**; the Rust core's worker threads used
~1 s of CPU each over the whole file. At 1 thread the libgomp share is 0 and the forward is the policy's own ops
(the damage op's pairwise families lead: `extractor_forward.py` `_spread_hp_damage` / `_other_edge_cells`).

**The played bits do not move.** The reveal file's recorded `OFF_BITS` / `OFF_OUTCOME_ALL` (every action, every p1
margin and log-prob bit, every p2 decision of its 24-game OFF play) reproduce exactly at 1 thread and at 2; every
other file compares plays inside one process at one compute, and passes.

**Measured** (agent cores `taskset -c <the 5+3 agent cores>`, `nice 19`, a live training run on the other cores; one file alone
per run, `-p no:xdist`, beside at most one other such run; each run's own `utils.cpu_meter` window over those 6
logical cpus, its own process tree subtracted; the before / after of a file are DIFFERENT windows, hence the factor
on each). "÷ factor" is wall divided by the window's contention factor: a rough quiet-equivalent, NOT a quiet-box
measurement (none was possible) — and the 2-thread barrier waits grow faster than the factor, so the before column's
÷ factor still over-reads a quiet box:

| file / play | before (2 threads): wall / CPU @ factor (÷ factor) | after (1 thread): wall / CPU @ factor (÷ factor) |
|---|---|---|
| the reveal file's OFF play alone (24 games) | 713 s / 631 s @ x3.48 (205 s) | 221 s / 135 s @ x2.81 (79 s) |
| `play_reveal_integration_test.py` | 6,799 s / 5,203 s @ x4.06 (1,675 s) | 1,736 s / 1,021 s @ x2.93 (592 s) |
| `play_cross_integration_test.py` | 3,531 s / 3,398 s @ x3.17 (1,114 s) | 1,407 s / 869 s @ x2.80 (502 s) |
| `play_many_integration_test.py` | 3,051 s / 3,041 s @ x3.06 (997 s) | 1,321 s / 796 s @ x2.83 (467 s) |
| `play_mirror_integration_test.py` | 2,567 s / 2,279 s @ x3.51 (731 s) | 805 s / 503 s @ x2.79 (289 s) |
| `snapshot_ladder_rust_integration_test.py` | 2,071 s / 1,845 s @ x3.48 (595 s) | 467 s / 284 s @ x2.86 (163 s) |
| `eval_sentinel_greedy_test.py` (4 threads before) | 5,726 s / 7,284 s @ x4.57 (1,253 s) | 250 s / 159 s @ x2.72 (92 s) |
| `play_edge_integration_test.py` (incl. its `slow` test: 421 s / 105 s) | 1,219 s / 1,087 s @ x3.44 (354 s) | 381 s / 237 s @ x2.81 (136 s) |
| `plateau_integration_test.py` | 658 s / 592 s @ x3.45 (191 s) | 310 s / 192 s @ x2.80 (111 s) |
| `untaught_rust_integration_test.py` | 566 s / 539 s @ x3.11 (182 s) | 241 s / 157 s @ x2.73 (88 s) |
| `eval_trace_gen_integration_test.py` | 570 s / 487 s @ x3.50 (163 s) | 198 s / 121 s @ x2.94 (67 s) |

⚠️ **They are still the routine gate's longest poles, and the per-call tier budget cannot see it.** Each keeps its
plays in MODULE fixtures, so the cost lands in a SETUP phase (the reveal file: one 1,735 s setup, four calls under
0.03 s) and the 30 s guard, which reads `call` durations only, never fires. At 1 thread the reveal file is still
~1,000 CPU-seconds on a contended box; it plays 160 games (5 cells x 24 plus 5 ledger requests x 8) and every one of
its four tests reads its OFF play, so no split cuts its pole without replaying that play in a second file. **They
are `slow` since 2026-10-19** (the owner's direction for a practical ship gate; § "The SHIP GATE" above).

### Targeted sets before a ship (owner, 2026-10-05)
The full serial suite is NOT required before every `/gen3ai-ship` — **"I prefer more targeted test suites."** Since 2026-10-19 the default is **the SHIP GATE** (`scripts/ops/ship_gate.sh run`, above: the whole routine set, ~15 min beside a live run). A TARGETED set the agent chooses by judgment (the tests that cover what it changed, plus the static gates) remains allowed when the agent has HIGH confidence the change is contained, **naming the scope and the reason in the commit body**; shared infrastructure (conftest, the model, the training loop, compile, `data/`, the Rust core, the launcher) or any doubt means the ship gate — plus the `slow` tests of the code it touched. The owner's 2026-09-30 rule still holds: the choice is the agent's, never an AUTOMATED test-selection framework.
🚨 **When main moves between your gate and your push, re-run the full gate on the rebased tree, or at least every test that READS the files the incoming commits added or changed, not only the tests in those commits' own folders** (orchestrator, 2026-12-24). That day a registration added a `fresh_arm_*.json` without its retention hold; `archive_grooming/fresh_cell_hold_test.py` reads every such file and was red on main, and a ship that re-ran the static tier, the new folder's tests and its own after rebasing went out without seeing it. `grep -rl` the added file names and their patterns under `src/` before choosing the shorter set.
🚨 **A change to ENGINE-FACING DATA (the team pool's packing, the teambuilder's fill, a `data/` table the core or the model reads) or to MODEL NUMERICS (a dtype, a solve, a reduction order in the forward) also runs the PLAYED-BITS goldens — `src/main/h2h/play_reveal_integration_test.py` (`OFF_BITS` / `OFF_OUTCOME_ALL`), ~30 min at one thread** — and re-records them with a cited cause when the move is intended: they are `slow`, so the ship gate does NOT run them (2026-10-19: T62 `bd3126e0` shipped on a targeted set and left the reveal file red on main until a bisect). **The ROUTINE tripwire is `src/agents/training/played_bits_sentinel_test.py`** (< 4 s in the ship gate beside a live run, 2026-10-19; ~6-9 s standalone, cold imports): the production network (seeded fresh + perturbed, CPU, one thread) plays itself for 17 decisions on the Rust core over 4 fixed pool teams that carry a teambuilder-filled Hidden Power Ghost mon, and pins two digests — `PACKED_DIGEST` (the teams' pack: fill, packing, the HP IV table) and `PLAYED_DIGEST` (actions + every fp32 masked log-prob bit). Verified: T62's `TAU_SOLVE_DTYPE` back to float32 moves `PLAYED_DIGEST`; the Ghost IV row reverted moves both. It is a tripwire, not a replacement: when it moves, re-record it by the procedure in its docstring (cause, digests, a log line) AND run the reveal file.
🚨 **A raised obs-semantics marker or a re-recorded ROUTINE numerics golden forces the SLOW ones (2026-11-10).** `src/agents/training/numerics_goldens.py` is the registry of slow goldens the model's numerics move: the reveal file's two digests and the two flag-OFF goldens of `src/agents/training/rust_rollout/overlap_integration_test.py`. Each registered file carries a `NUMERICS_ANCHOR` stamp: a hash of `OBS_SEMANTICS_VERSION` (the config version at which a model input's MEANING last changed), every torch build's learner-golden update hashes and the sentinel's two digests, as they stood when the file was last RUN. The routine `numerics_goldens_test.py` fails while a stamp is stale, so a commit that raises the marker or re-records the learner golden or the sentinel passes its gate only after each registered file is run, re-recorded where it moved (its own procedure, with the cause) and re-stamped (`python -m agents.training.numerics_goldens` prints the anchor and what is stale); the re-stamp is an edit to the slow file, so "the slow tests of code you touched" covers it. A slow test that reads a sha256 constant must be registered or exempted with a reason (the same test). Why: the overlap file was named by no rule and went red on main twice behind model changes (`d4af9f1e2`; then config v165 to v168, four commits), and the marker is in the anchor because v166 (`7a0153b46`) moved the overlap goldens and NO routine golden (all four commits raised it); `MODEL_CONFIG_VERSION` is not, since a bump for a new per-run setting changes no numerics and would cost a 30-minute reveal run each time. Limits: the stamp states that the file was run and proves nothing (its slow-record row is the evidence), and a change that moves a slow golden while no routine golden moves and the marker is not raised (an engine fix; a model-internal change that skipped the marker's by-hand rule) is found only by the slow sweep.

### Everything, including the slow tiers (requires symlinked deps/pokemon-showdown + chrome)
**Run this in CI, or when a unit's blast radius warrants it** (not required before every `/gen3ai-ship`; see above). ~47 minutes serial (2026-09-29); the browser suite is ~19 s of it.
```bash
export PYTHONPATH=$PYTHONPATH:src && /home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3 -m pytest src/ -q
```

⚠️ **A FRESH WORKTREE pays for a cargo build on its first rust-backed test**, which
saturates every core and can turn the contention-scaled per-battle timeouts into a wall of
TIMEOUTs. Observed twice, both times misreading as a rust defect: `bridge_impl_parity` reported 8
of 12 battles timed out and one transport error, and `better_line[rust]` reported a candidate
divergence — **both passed on the warm tree with no code change.** Build the binaries first, or
discount the first run in a new worktree — `./scripts/bootstrap.sh --skip-env --with-rust --no-check`
builds the release (the simulator AND rust_env's cdylib, which `main.anchors --our-search` loads) AND the self-check set (2026-10-12; measured cold on the 3 agent cores at nice 19:
~34 s per crate x profile, ~2.5 min for the set — not the "40 min" once reported, which was builds
contending mid-gate). **The suite runs the EMISSION SELF-CHECK build** (the root
`conftest.py` sets `POKESIM_EMISSION_SELFCHECK=1`, so every rust child is `target/selfcheck/<bin>`:
every emitted protocol line checked as it is emitted, a failure kills the child —
`designs/rust_sim/emission_selfcheck.md`), so that is the build to warm:
```bash
cargo build --profile selfcheck --features emission-selfcheck --bin sim_bridge --bin search_driver --bin core_events --manifest-path src/rust_sim/Cargo.toml
```
The fuzz scripts run on it too when run directly (`sim_bridge_bin._auto_selfcheck`: an entry script
named `*fuzz_test.py`). A benchmark runs the PRODUCTION build (`cargo build --release`) — it measures
what training pays.

### Fuzz tests (`*_fuzz_test.py`, run directly as scripts)

🚨 **The poke-env fuzz suite is DELETED** (T27 P6 slice 6d-2, 2026-10-08): `action/fuzz_test.py`,
`training/poke_env_gaps/` (all 23 — the transition / abilities / item-consumption / move-outcome / snatch /
incoming-damage / move-alignment / faint-attribution / damage-op / recency / pair-history / sleep-wake / Wish /
assembler / Baton Pass / reading-fixes checks), `battle/event_log_fuzz_test.py`, `battle/live_view_memo_fuzz_test.py`,
`training/obs_roundtrip_fuzz_test.py`, `training/hidden_power_tracker_fuzz_test.py` and the rest of the scripts that
drove a poke-env `Player` through the in-process bridge: their subject (the Python battle layer, trackers and encoder)
is gone. What holds the Rust core is `designs/rust_sim/encoder.md` §6a and the rust_sim fuzzers
(`designs/rust_sim/fuzzers.md` — the A/B fuzzers, the byte fuzz; the core corpus is `src/agents/battle/core_corpus_test.py`). The constructed-scenario DamageOperator
physics probe that lived beside them (`damage_op_probe_fuzz_test.py`, the OMNISCIENT `utils/bridge/damage_probe.js`)
went with the directory; its three helpers live on in `agents/model/beatup_sim_parity_test.py`.

### THREE TEAM SOURCES — the pool, the procedural generator, and the LADDER-USAGE corpus

Every gate that plays teams can play three sources (`utils.team_sources`, `gen3_ladder_usage_corpus_v1`):

| source | what | surface |
|---|---|---|
| `pool` (default everywhere) | the 719 training teams | what training plays; one narrow human meta |
| `procedural` | `src/rust_sim/harness/ou_random_teams.js`, Smogon-derived, `TeamValidator`-legal, seeded | wide, on-format, no human built it |
| `ladder` | the Metamon `hl_05_26` gen3ou PUBLIC-LADDER teams, filtered to what the ENGINE plays (`src/utils/ladder_corpus/`) | the teams people bring — where the Heal Bell crash hid |

**The corpus is a TEST corpus, never a prior**, and it lives under `src/utils/ladder_corpus/`, NOT
`data/` (pinned runs read `data/` from main). Filter: `Teams.import` + six Pokemon +
`TeamValidator('gen3ou')` + every species / move / item / ability RUNS in the engine
(`scan_move_probe`, the oracle — not the fuzz picker's `isModeledMove`, which rejects Sleep Talk).
Rebuilt 2026-10-27 after gen-3 full parity: **all 22,862 kept**; the 09-24 build dropped 49 (Metronome 11,
Shell Bell 11, Snore 10, Psywave 9, Fly 3, Blast Burn 2, Dig / Grudge / Triple Kick 1) that the engine now
plays. The rebuild reshuffled every tier (they are prefixes of one seeded permutation of the kept set). `manifest.json` records the filter, the counts and every tier's sha256; every
reader (Python and JS) REFUSES a data file that does not match. Rebuild (deterministic, `--check`
proves the committed bytes reproduce, the `slow` `ladder_corpus_test.py` runs it): `python -m utils.ladder_corpus.build`.
The engine verdict is PINNED (`ladder_usage_v1` in `src/utils/team_corpora/engine_pins.json`, the training corpora's
`engine_pin`): a grown engine moves nothing, a lost id throws; a rebuild that takes new teams updates the pin from
the new manifest in the same commit.

| tier | teams | runs in |
|---|---|---|
| `commit` | 16 | the COMMIT-tier recorded battles (`ladder_0`, `ladder_1` of the Rust Core parity fixture) |
| `milestone` | 800 | the fuzzers' default draw (and, until P6 slice 6c, slice E/V MILESTONE: 2 × 150 battles, 600 teams once each) |
| `full` | 22,862 | the CUTOVER tier; `--ladder-tier full` soaks |

```bash
node src/rust_sim/harness/ab_fuzz.js --mode ladder [--ladder-tier full] --battles 200      # + --protocol --format gen3ou
node src/rust_sim/harness/bridge_ab_fuzz.js --mode ladder --format gen3ou --battles 100
node src/rust_sim/harness/gen_sim_bridge_diff.js --mode ladder --format gen3ou --persistent --battles 100
```

The parity harness's hook was `rust_core_parity.play(key, source="ladder")`, so slices T and O got
all three sources by calling it; the harness is deleted (P6 slice 6c), and the Python fuzz scripts that took
`--team-source` went in slice 6d-2 — the rust_sim harness commands above are the consumers.
(Its ladder MILESTONE tier had NAMED known divergences, `rust_core_parity.LADDER_KNOWN_DIVERGENCES` — EMPTY since the
Rust Core deletion pass, so nothing is lost with it.)

**The FULL Metamon smoke is DELETED** (`main/ladder_usage_smoke.py`, T27 / P0 dead-code removal, 2026-10-06): it was a
one-off, banked measurement (2026-09-24: all 22,862 ladder teams, 11,431 battles on the NODE bridge, both players encoding
every decision with the Python encoder, 0 failures of 11,431 — the record is
`designs/research_state/measurements/ladder_usage_smoke_2026-09-24/`), with no caller. Its subject (a Python poke-env parse
crash or encoder crash on a ladder team) is the Python agent's, which the poke-env retirement removes; the ladder source
of the fuzz and parity gates above is unchanged.

**The Rust core CUTOVER stress and the M5 milestone harness are DELETED** (`main/rust_core_cutover/`, `main/rust_core_m5/`, deletion pass U3): the cutover is done, and the Python env they compared the core against is gone. Their pre-registered targets and verdicts are history (`designs/endstate/program_rust_core.md` §3, the ledger). The pattern they proved — minutes-long units, one atomic row each, resumable, `nice 19`, a worker cap, a governor on the live arm's fps, run from a `git archive` PIN (never a worktree: a binary compiled in a worktree panics once it is removed) — remains the template for any new long measurement driver.

### E2E tests (`*_e2e_test.py` / `*_fuzz_e2e_test.py`, require a live server)
```bash
# Start server first: npm run showdown -- 9XXX
# (the poke-env e2e scripts — action/telemetry_e2e_test.py, poke_env_gaps/effectiveness_fuzz_e2e_test.py — are
#  DELETED with the Python battle layer, T27 P6 slice 6d-2; the live-play path is main.live, see live_integration_test.py)
```

### Benchmarks (`*_benchmark.py`, run directly as scripts)

Six profilers, each answering a different question. All print a loud **"THE BOX IS BUSY"** banner
via `warn_if_contended()` when the box is not idle — a benchmark's output IS the measurement, so
its bounds are never scaled, only warned about.

🚨 **An A/B over repeated updates must RESTORE every update counter per repeat and COUNTERBALANCE
the arm order** (T F F T, never T F T F). `_n_updates` drives `--diagnostics-every`, so un-restored
repeats run different optional probes, and a fixed order confounds the arm with its position. The
2026-10-01 cuDNN-flag read had both confounds; its 2.6 % gap was not attributable to the flag, which
ran zero kernels (`research_state/measurements/own_ppo_loop/`). `learner_benchmark.capture_model_state`
/ `restore_model_state` do the restore.

```bash
export PYTHONPATH=$PYTHONPATH:src
# WHERE the Rust ENCODER's time goes — THE mandatory before/after benchmark of an observation change (P6):
#   `core_events --obs --obs-bench` at a seeded sample of the obs golden's banked decisions
python -m agents.observation.rust_encoder_benchmark [--decisions 40] [--reps 300]
# (the Python-path profilers `obs_build_benchmark.py`, `trainer_turn_benchmark.py` and `live_view_build_benchmark.py`
#  were DELETED in P6 slice 6c with the Python encode path they profiled)
# (the searched-decision profiler `main/search_dividend/search_decision_benchmark.py` was DELETED with the whole
#  `main.search_dividend` battery in P6 slice 6d-1; the in-process search tree's own benchmark is
#  `python3 src/utils/rust_env/successors_benchmark.py`)
# WHERE ONE PPO UPDATE's wall goes — the REAL train() of arm C on ONE real rollout buffer (collected by
#   the trainer in-process as a fork into ~/gen3ai_archive/learner_bench/, never models/), K repeats
#   from identical state; phases (sync-bracketed), ablations (incl. `diag_skipped`: an update the
#   --diagnostics-every cadence skips, at the run's own flags), a per-epoch torch.profiler read (T13).
#   cuda REFUSES a GPU with any compute process or a live trainer; --tiny is the CPU code-path check
python3 -m agents.training.learner_benchmark run --device cuda --run <run> [--k 5] [--warmup 1] [--buffer <pkl>] [--publish <dir>]
python3 -m agents.training.learner_benchmark run --device cpu --tiny --run <run>   # --run (or --model) is REQUIRED: no default arm
# HOW FAST IS THIS CARD — the FROZEN GPU suite (T13, the GPU-upgrade decision; FIXTURES only, no run data, so it runs
#   on a rented box from the public repo): the production update at bf16 + fp32, two larger-micro-batch points (the
#   VRAM-headroom question), rollout throughput through the real trainer against a fixture self-play pool, nvidia-smi
#   around every phase; ONE JSON (`gen3_gpu_bench_suite_v1`). Runbook + the comparison table:
#   designs/ops/cloud_gpu_benchmark.md. GPU only under a LEASE locally; --quick is the CPU code path (~3 min)
python3 -m agents.training.gpu_bench_suite run --out <dir> [--tag <name>] [--meta dph=0.26]
python3 -m agents.training.gpu_bench_suite run --out <dir> --quick           # CUDA_VISIBLE_DEVICES="" is fine
python3 -m agents.training.gpu_bench_suite compare <a.json> <b.json> … --reference <tag>
```

🚨 **`learner_benchmark` (and `main.compile_inventory`, which reuses its argv builder) runs K9(b)'s
behaviour check at `--behaviour-check warn`.** A PINNED buffer's stored log-probs come from the
rollout that collected it — another code and torch — so the check compares the learner with a different
program by construction.

🚨 **Both tools drop, from C's recorded command, every flag the trainer's parser no longer knows**
(`learner_benchmark._unknown_to_the_trainer`): each deletion unit removes flags that command still types
(`--matmul-precision`, the entropy boosts, `--no-value-true-team`, …) and one unknown flag is an argparse
exit that kills the worker before it measures anything.

🚨 **Both tools measure the LEARN LOOP's update, never the trainer's STARTUP update.** The trainer runs a real
`train()` BEFORE `learn()` — the CUDA fit check's dry update (`update_fit.dry_update`, on a tiled FIXTURE of the
buffer's declared shape). A worker that replaced `train` for the whole process took that call as its
measurement: the compile inventory's time stage timed a 2-env, 4,096-row fixture (0.32 s) instead of the pinned
98,304-row buffer, wrote its result and exited before `collect_rollouts` ever ran (K2, 2026-10-02: the reason no
fp32 baseline could be banked), and the benchmark's fresh-collection mode would have pickled the fixture as "the
rollout". `learner_benchmark.learn_loop_only` / `install_worker_hooks` are the fix — the tool's `train` is live only
from the loop's first `collect_rollouts` (`_WORKER["learning"]`), and the time stage refuses to run unless
`buffer_restored` — pinned by `learner_benchmark_test::test_the_tool_never_takes_the_trainers_startup_update`
(the REAL dry update on the golden learner; it fails on the revert). Both workers run their repeats inside
`global_rng_guard.isolated_global_rng()` (each repeat SEEDS the global streams to replay the same minibatch
permutations, and a global reseed after the learner froze is `FATAL_CONFIG`). The time stage REQUIRES
`--keep-prewarm`: the K8 regions are installed by the compile sentinel, and the old skip-the-prewarm variant
replaced the sentinel, never installed them, and died "not compiled" after the whole startup.

🚨 **`learner_benchmark`'s bracketed phases are NOT the un-bracketed update cut into pieces.** Every
mark adds a `torch.cuda.synchronize()`, which removes exactly the CPU/GPU overlap an update with
~270 host-blocking scalar reads per micro-batch lives on. So it reports BOTH train_ms sets, and the
launch/sync-bound question is answered by the profiler windows (GPU busy % = device-interval union
over the window's span; launches and syncs per micro-batch), not by the phase table.

🚨 **A cProfile SHARE IS NOT A WALL SHARE, and it has already cost this project a wrong
priority.** `designs/rust_sim/one_sided_view.md` carried "`map_actions_at` is ~24% of the (since
deleted) view road's per-arm wall" off a cProfile run; measured with `search_decision_benchmark`'s wall timer it
is **1.2%**, and re-running that same benchmark UNDER cProfile does not restore the 24% either.
In the same pair, encode reads 9.5% un-profiled and 15.6% profiled and the action mask 14.7%
against 2.2%. Rank work by a wall measurement; use cProfile to find WHICH function, not HOW MUCH.
(`designs/research_state/measurements/search_profile_2026-09-22/README.md`.)

🚨 **Every change under `src/agents/observation/` — and to the Rust encoder — must run
`python -m agents.observation.rust_encoder_benchmark` before/after and confirm no meaningful regression** (P6 slice
6b: the row every run reads is the Rust encoder's). The gate and how to read it are in
`designs/rust_sim/encoder.md` §8. Absolute µs scale with machine load; compare a same-session before/after.
(The Python benchmarks that used to gate this — `obs_build_benchmark` with its canonical baseline and load-stable call
counts, `trainer_turn_benchmark` with its `--pin-battles` rule, `live_view_build_benchmark` — were deleted in slice 6c; the
lesson they carried stands: **unpinned, a benchmark that walks a fresh random battle per invocation profiles a different
board each time, and the run-to-run spread can exceed the effect and carry the wrong sign** — pin the board before an A/B.)

⚠️ **A memoized value is billed to whichever stage asks for it FIRST.** `battle.live_view()` is
memoized per state-epoch and five stages read it, so the whole board build was charged to
`obs: legal + mask` — which was then named as the next optimization target on the strength of a
number that was 88% someone else's work. **When a stage looks expensive, check whether it is merely
first.** (The deleted `trainer_turn_benchmark` timed the shared build on its own line.)

Baselines with their provenance:
`designs/research_state/measurements/post_paydown_baselines_2026-08-23.{json,md}`; the superseded
figures and the full share tables are in
`designs/research_state/claude_md_archive/benchmark_measurements.md`.
### Performance-shape tests — speed is checked by STRUCTURE, plus a benchmark at milestones (owner, 2026-10-02)

**There is no wall-clock gate.** `compiled_perf_guard_test` (one production update held to a banked time) was RETIRED:
a timing test is noisy, needs an idle box and goes stale — its only baseline was TF32's, which K2 retired and left it
skipping, blind, until lane C re-measured it. Performance is checked two ways:

1. **Deterministic functional tests of the properties that make the update fast** — counts and graph facts, never a
   time, in every routine gate. The audit (existing + new), what each catches:

| property | test | catches |
|---|---|---|
| the compiled inventory EQUALS the declaration (graphs = regions × signatures, one cache entry per region code object) | `compile_regions_test::test_the_compiled_inventory_EQUALS_the_declaration_table` (two real updates + eager rollout forwards of every mask dtype at batch 4 and 1 — which take NO region route — then the count) · `test_the_run_asserts_the_compiled_inventory_equals_the_declaration` | an extra, missing or duplicated region graph; a region that stopped compiling |
| 0 compiles / rejections after the lock | the same test (`compiles_after_lock == 0`) · `compile_control_test::test_b_*` (a new shape / new code object after the lock is the typed FATAL), `test_an_UNDECLARED_signature_on_the_FIRST_iteration_is_FATAL_not_absorbed`, `test_attach_locks_BEFORE_the_first_iteration…`, the cache-limit detector tests · `r1_declared_levers_test` (every lever an update reaches is declared at startup) | a recompile in the steady state (each is seconds to minutes), an undeclared signature |
| no silent fall-back to eager | `compile_regions_test::test_a_region_that_runs_EAGER_on_its_COMPILED_route_is_FATAL`, `test_dynamo_DISABLED_at_startup…`, `test_the_lock_refuses_every_switch_that_makes_dynamo_run_eager_silently`, `test_a_graph_break_INSIDE_a_region…`, `test_a_RAGGED_micro_batch_is_REFUSED_by_R1s_dispatcher_and_compiles_nothing` (fails on revert of the F9 deletion: the old route returned an eager loss), `test_each_update_records_its_compiled_and_eager_region_calls` | a region whose compiled route ran its Python body; a graph break; a ragged micro-batch run eager or compiled as a new signature |
| **every micro-batch of a REAL update takes R1's compiled route, none eager** *(new)* | `update_performance_shape_test::test_a_real_update_runs_every_micro_batch_through_R1_compiled_and_none_eager` (+ its teeth) | R1 routed AROUND its dispatcher — the eager body run uncounted; a dispatch that is neither a training micro-batch nor a gradient probe's re-run. The pin is of TRAINING micro-batches: a diagnostic update's probes re-run R1 through the same counted route (`probe_forward.py`), so `dispatches == micro-batches + probe re-runs` (the re-runs counted at `ProbeForward.__call__`) and a probes-skipped update is exactly the micro-batch count. **The 2.9× regression the benchmark read (116 s vs 40 s, share 0.000) leaves every run-level FATAL silent**; only the route counts of a real update see it |
| **a bounded number of host scalar reads per update** *(new)* | `update_performance_shape_test::test_a_real_update_makes_a_bounded_number_of_host_scalar_reads` (exact pin, the constant `GOLDEN_UPDATE_HOST_SCALAR_READS` with its history, on the golden's 8-micro-batch update with the probes on AND skipped: every read is AdamW's host-side `step` read and the probes' R1 re-runs add none; the plant is counted on the probes-skipped update; production 9,942 vs 66,784 before K8) | a `.item()` / `float(tensor)` added to the per-micro-batch path (each is a device sync; ×480 micro-batches per production update) |
| **host SYNCS per update bounded by the update's SHAPE** *(T25 item 1, `gen3_batched_host_reads_v1`)* | `src/agents/training/host_sync_guard_test.py`: one CPU update traced by `host_sync_trace.HostSyncTrace` (a residency-aware `TorchFunctionMode`: `.item()` / `float` / `bool` / `.tolist()` / `.numpy()` / `.cpu()` / `.to("cpu")` / data-dependent shapes, a read of a HOST tensor not counted) — a plain update ≤ one transfer per optimizer step + 2 (6 on the golden, was 36), a diagnostics update ≤ steps + accum + 6 (13, was 102), and no sync at a retired per-micro-batch site; plus a static scan for `synchronize` / `wait_stream` / `.cuda()` on the update path | a per-micro-batch read (the pack's `.cpu()`, the calibration's four `as_numpy`, the clip check's two reads) coming back — each a full GPU-queue drain ×480 per production update |
| **the ride-along heads' micro-batch path makes ONE host read, and changes nothing it computes** *(T25 next lever 1)* | `src/agents/training/ridealong_host_sync_test.py`: HEAD's `_ridealong_update`, variant step and RND methods kept as the ORACLE, compared bit for bit (heads, RND buffers, both Adam states, every `ridealong/*` scalar, the RNG) on a clean run, a micro-batch with no win labels (the rare path), a NaN observation, and a real `train()` (policy, PPO optimizer, all logged scalars); `HostSyncTrace` counts 1 read per micro-batch where HEAD's path counts > 100, and the `train()`-level trace puts every meter read after the last micro-batch read | a `.item()` / `float(t)` / `bool(t)` / boolean-mask index back on the ride-along micro-batch path — ~120 host syncs per epoch-0 micro-batch, the first draining the GPU queue (window C: epoch 0 85.6 % GPU-busy vs ~95 %) |
| **attention lowers to the FUSED SDPA kernel, not MATH** *(new)* | CPU: `update_performance_shape_test::test_R1s_attention_profile_on_cpu_is_pinned` (R1's AOT forward graph: 2 fused + 2 MATH on the golden) · CUDA (`slow`, `GEN3AI_TEST_ALLOW_GPU=1`): `test_on_cuda_the_trunk_layer_dispatches_a_fused_sdpa_kernel_not_math` (`_scaled_dot_product_efficient_attention`, never bmm + `_safe_softmax`) | a global `enable_*_sdp(False)`, a hand-rolled attention, a forced `sdpa_kernel(MATH)` (+5.2% of R1 fwd+bwd, `measurements/k6_k8/r1_noise/`). The CUDA cell is the trunk's pin (on CPU a grad-requiring bias is MATH by construction); the CPU cell is the routine-gate net |
| the micro-batch is never re-copied whole from the host per micro-step | `instrumented_ppo_device_batches_test`: resident = ONE copy per update (`copies == 1`); staged (production's default) = one copy per micro-batch (`copies == micro-batches`) and **`test_the_staged_gather_moves_one_micro_batch_per_micro_step_never_the_whole_buffer`** *(new: the bytes per copy = one micro-batch, 2 in flight)* | a gather that stages the whole buffer per micro-step (~11 GB of H2D per update at production shape) |
| **an eval-ledger claim / append / request-scoped read costs the same at any archive size** *(new, F-ED-22)* | `eval_ledger/index_test::test_a_cycle_parses_the_same_lines_at_any_archive_size` · `test_a_read_of_one_request_parses_only_its_rows_at_any_archive_size` (EXACT equality of `store.IO` line counts between a 2- and a 12-cycle archive, and the fast path TAKEN) + their teeth `test_the_counters_see_the_pre_index_full_fold` (`GEN3AI_LEDGER_INDEX=0`: the same counter grows) | a regression to a whole-archive fold per claim (7 µs per event: 0.5 s per claim at 50,000 events) or a reader that silently falls back to the scan |
| no CUDA stream / CUDA graph / optimizer / parameter / module built after startup | `learner_lifecycle_test` (`test_healthy_steps_after_the_freeze_acquire_nothing`, `test_a_production_surface_update_acquires_nothing…`, the lazy-acquisition FATALs) · `learner_lifecycle_gate_test` (static: no training-step path constructs one, `cuda_resource` kind included) · `instrumented_ppo_device_batches_test::test_on_cuda_staged_updates_strand_no_cache_on_a_new_stream` (`slow`, CUDA: forty staged updates hold ONE stream's cache and a flat reserved total) | a per-update stream (the +46–66 MiB/update climb of sizing arm B), a lazy optimizer |

   Every new test carries a TEETH case or was run against the planted regression through the same seam (`update_performance_shape_test`'s
   module docstring; the planted failures are listed in the commit). **When a pin moves on purpose** (the host-read count after
   removing a read, the attention profile after a deliberate change) update the number in the same commit and say why — an
   exact count is a reviewed edit, never a threshold that drifts.

2. **The on-demand update BENCHMARK, at milestones** — after a torch upgrade, before a baseline run, on suspicion:

        scripts/ops/gpu_lock.sh timeout 1260 scripts/ops/mem_cap.sh 48 python -m main.compile_inventory run \
            --stage time --device cuda --keep-prewarm --unbracketed --run <run> --buffer <pkl> --out-root <dir>   # ≈ 6.5 min, idle GPU

   It times the production update on a pinned rollout buffer (`--buffer`, a `learner_benchmark` `rollout_buffer.pkl`
   collected by the checkpoint `--run` / `--model` names; `--buffer` and one of those two are REQUIRED, there is no default
   arm) and reports the profiled compiled share. The 2026-10-02 read below used arm C's 98,304-row buffer (`ai_v14_02_lbat_ctrl`, config v123),
   which is pre-era and no longer loads, so a re-run needs a run that loads at HEAD and a buffer collected from it; `learner_benchmark` gives the phase / kernel breakdown. The pinned buffer is reused on the Rust core since lane C
   fixed the tools to leave the trainer's startup update (the fit check's dry `train()`) alone. Its 2026-10-02 read — 40.17 s,
   compiled share 0.892, n = 5 — and the planted-regression and loaded-box units are in
   `designs/research_state/measurements/k6_k8/update_benchmark_fp32/`; **a read, not a baseline: it goes stale, re-run it.**

### What "fuzz test" means in this project

**Fuzz tests run real battles and validate observations or behaviour against ground truth** — the protocol stream,
or the omniscient engine. They are NOT deterministic scenario tests with fixed inputs. Since T27 P6 slice 6d-2 the
battles are the RUST core's: the env core's seeded rows (`utils.rust_env.fixture_battles.play_rows`), a core trace
(`core_trace_integration_test.record_core_battle`), or `core_events` over a recorded corpus — and the truth is the
engine (`present/audit.rs`'s board audit, `tests/obs_facts_truth_test.rs`) or the protocol the core itself emitted.
(The former pattern — a poke-env `Player` subclass intercepting raw lines and checking the Python encoder's row — went
with the Python stack.) When asked to write a fuzz test, check real battles against ground truth rather than writing
parametrized unit tests with hand-crafted mock objects.

🚨 **A fuzz SCRIPT wants a new battle every run; a pytest-collected TEST wants the same battle
every run.** A fixture seeded from the wall clock plays a different battle every run and
eventually plays the one that *skips its own assertion* — a battle too short to anchor, a tie
that empties the frame, a line the search outruns. Three shipped and were chased as flakes
(`better_line`, `cf_audit`, and the guards this rule was written from). So a collected test
takes its battles from the Rust core, seeded end to end — **`utils.rust_env.fixture_battles.play_rows(n, seed=…)`**
for rows, **`main.prober.core_trace_integration_test.record_core_battle(lib, out_dir, key=…)`** for a core trace
(the twin of the deleted `obs_roundtrip_fuzz_test.record_fixture_battle`) — reproducible across processes, `key` /
`seed` selecting a different deterministic battle when you want variety — and asserts its precondition rather than
branching on it (`if x is not None:` around
the decisive gate is the antipattern's second half; it fails green). ⚠️ **`random.seed(k)` is
NOT enough**: two players share the global `random` and the bridge interleaves their
`choose_move` calls, so the draw order still diverges (`golden_obs_capture`, deleted in P6 slice 6c, measured the
decision count swinging by hundreds). Reproducibility needs every randomness source *removed* —
fixed teams, a per-player RNG, a fixed sim seed, **and `concurrency=1`**. Where a test needs a
*qualifying* battle (the deleted cf_audit's non-tie, an ending branch arm), redraw over a bounded FIXED
sequence of keys.

🚨 **The concurrency clause is the one that gets missed, because the seeds look sufficient.** They
are not: with the sim dice, both players' policy sampling AND the pool sequence all pinned, a
`run_local_battles(..., concurrency=3)` measurement still wandered — two runs produced **1193 vs
1141 captured states with per-arm levels up to +0.043 apart** (measured 2026-09-03, the offline
collateral-KL column). Interleaved battles consume the shared streams in a *scheduling-dependent*
order, so the seeds are consumed in a different sequence each run. At `concurrency=1` the same two
runs are **byte-identical** — same state count, every value equal to 6 decimals, same sha256. A
measurement that needs quotable LEVELS must therefore serialize; one that needs only orderings or
paired differences may keep the concurrency and say so. Prefer REFUSING the unreproducible
configuration over emitting a quietly-wandering number
(`designs/research_state/measurements/reuse_batch_2026-09-03/offline_collateral_kl/` does this, and
keeps the divergent runs as the evidence).

**The "per-player RNG" half is now a set of five OPT-IN seeds**, one per drawer that used to reach
into a process-wide RNG — `$GEN3AI_{PLAYER,TEAM,POLICY,POOL,STALLER}_SEED`, or the matching ctor
kwargs. Every default is unchanged (unseeded, the RNG *is* the shared module), and any paired-arm
design over battles should set all five. Measured: under the **same fixed sim seed**, unseeded arms
played different games (84/145 turns vs 212/233, different winners); seeded they were identical.
The table, the four seams, and the census that found them are in
`designs/training/eval_and_rating.md` → *GLOBAL-RANDOM COUPLING* and
`designs/research_state/measurements/global_random_sweep_2026-08-30.md`.

---
