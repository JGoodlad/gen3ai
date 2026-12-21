# The prober web app as a SERVICE — deployment, staleness, the run picker, access, jobs, overload, the contract

Owned by this tree (always current), lifted out of `src/main/prober/web/CLAUDE.md` on 2026-10-10.
The leaf keeps the rules and the map; this doc keeps the reasons and the measurements. Pages and
what they render: [`web_pages.md`](web_pages.md). Tests and the browser gate: [`web_tests.md`](web_tests.md).

## 1. Deployment

**DEPLOYED at https://prober.g5d.io** — a `gen3ai-prober-web.service` systemd user unit binding
`127.0.0.1:6008`, with `cloudflared` forwarding to it, exactly like TensorBoard (`:6006`) and the
model viewer (`:6007`). The unit is reference-copied at `scripts/workstation/gen3ai-prober-web.service`;
it is pointed at **`models/`** (not one run) so a new generation needs no restart — the header carries
the run picker. The unit pins the service to the **agent cores**, read at each start from the split's
owner (`taskset -c "$(python -m utils.core_split agent-cpus)"`, `designs/ops/core_split.md`), at nice
10: a crawler's CPU (section 10) must not land on a live trainer's cores, and a start that cannot read
the split fails rather than run on every core. **No Cloudflare Access**: the owner's decision (2026-08-09) is that this is an
open-source model whose outcomes and traces are meant to be public, same posture as `model.g5d.io`.
(The leaf once said "LOCAL ONLY — there is no g5d.io hostname"; true when written, false by
2026-08-18 — deployment facts belong next to the thing deployed.)

```bash
# ad hoc, on the workstation (the deployed instance is the systemd unit above)
python -m main.prober.web /home/goodlad/dev/gen3ai/models/
# from anywhere else without the tunnel, over SSH
ssh -p 2222 -L 6008:localhost:6008 goodlad@workstation.g5d.io   # then http://localhost:6008
```

Port **6008** by default, beside TensorBoard (6006) and the arch viewer (6007). Bind loopback and put
a tunnel in front, as `src/agents/model/arch_viewer_serve.py` does for model.g5d.io — never
bind a public interface. Operational detail: `scripts/workstation/GCP_INFRASTRUCTURE.md` → *Prober web
views*.

## 2. ONE REVISION, or a 500 — the staleness contract

**Jinja reloads a changed template from disk. Python cannot reload a changed module.** So a long-lived
server drifts into serving NEW templates against OLD code — not a stale page but a broken one.

**Measured 2026-08-18:** the service had been up **5 days**; every `/battle` for a current run returned
**HTTP 500** — `UndefinedError: 'dict object' has no attribute 'win_prob'` — because a template shipped
two days earlier read a key the running `session.py` predated. `Restart=always` never fired: **nothing
had crashed.** systemd called the unit healthy, the tunnel agreed, and the only symptom was a user
saying they could not load a game.

Two mechanisms close it, and both are needed:

1. **Templates are pinned to the process** (`templates.env.auto_reload = False`, set in `create_app`).
   A stale process serves a COHERENT old page instead of a hybrid. The cost is real and accepted:
   editing a template locally needs a restart.
2. **A watchdog replaces the process when it falls behind** — `scripts/workstation/prober_web_watchdog.sh`,
   driven by a systemd `.timer` every 2 minutes. It compares `/api/health`'s **`revision`** (the git sha
   of the source THIS PROCESS imported, captured once, never re-read) against the repo's HEAD, and
   restarts on a mismatch. It **defers while `jobs_running > 0`** (a restart kills a multi-minute
   `falsify_scan`) and **verifies the replacement came up on the new revision**, because "restarted
   successfully" into a crash-loop is the same class of lie it exists to catch.

**The same watchdog restarts a process that is up but not answering** (section 10: on 2026-12-20 it
failed every tick on "health check unreachable" for 80 minutes and restarted nothing, because it
restarted only on stale code). `/api/health` is exempt from admission, so it answers under any load
the app sheds; three consecutive failed ticks (unreachable or unparseable, about 6 minutes) mean the
event loop itself is wedged, and the unit is restarted. Restarts back off: after one, the next is not
before 10 minutes, doubling to a 2-hour cap, and the count is forgotten only once the service has
stayed healthy past that wait, so a service that relapses after each restart is restarted a few times
a day, not every tick. The streak lives in `~/.local/state/gen3ai/prober_watchdog.state`
(`fails restarts next_ok admitted`; failing to write it is itself a failed check, since an unrecorded
streak never reaches three); `--dry-run` restarts nothing and records nothing. A health restart does
not wait for a running job: there is no health response to read the job count from.

**A tick also fails when health answers but no work is done**: every admission slot held
(`load.inflight >= load.max_inflight`) and `load.admitted` unchanged since the last tick. Health is
exempt from admission, so handler threads that never return would otherwise read as a healthy service
that answers 503 to everyone. A crawl being shed is not this: its `admitted` moves every tick. A body
that is not the health object (a proxy's error page, valid JSON of another shape) is a failed tick
too, never a stale-code restart.

`revision` is keyed on the SOURCE directory, not the process CWD: those coincide today and would
silently diverge the moment anyone served a worktree. Known limit: an **uncommitted** edit does not
move HEAD, so it does not trigger a restart — hand-edit under the service and you restart it yourself.

Gate: `staleness_test.py` — the pin asserted AND behaviourally proven by editing a template
mid-process, each verified to fail when `auto_reload` is put back; the watchdog driven end to end
through the real script with a stubbed `systemctl` and a fixed clock (current / stale / no-revision /
job-deferred / unit-stopped / unreachable; three failed ticks restart and two do not / a restart that
brings health back / the backoff and its doubling to the cap / a healthy tick ends the streak but
keeps the backoff / dry-run / an unparseable or wrong-shaped response / slots held with nothing
admitted / an unwritable state file), and the reference unit's limits.

## 3. Run picker + path confinement (`runs.py`)

Point the app at a **models directory** and it enumerates the runs inside it; point it at a **single
run** and the picker offers exactly that one (the root is NOT widened to the parent — pointing at one
run must never make its siblings reachable).

**No client string is ever joined to a path.** The server enumerates the children of the models root,
and a request's `run` value is only tested for MEMBERSHIP in that enumerated set. A traversal string
cannot appear in a directory listing, so it cannot select anything. Deliberately not input
sanitisation — sanitising is a blocklist you can be wrong about; membership is an allowlist you cannot.
`runs_test.py` is written as a list of attacks (`../../etc`, `%2e%2e%2f`, `run_a/../../x`, NUL bytes,
absolute paths…), each asserting that nothing resolves.

**Symlinks are asymmetric, by the owner's decision (2026-08-09).** The launcher used to surface
worktree-isolated runs into `models/` as symlinks (since 2026-10-02 every run lands in the main
archive directly, but old links remain in the archive). So:

- a **direct child** of the models root may be a symlink; it is resolved ONCE at enumeration and the
  resolved path becomes that run's canonical root;
- **nothing deeper** may be — a run containing a symlink at any depth is REFUSED outright (loudly, not
  skipped: a link planted inside a run is the one remaining way to read a file outside it). The audit is
  a `followlinks=False` walk, cached per run (~7k entries on a real run).

Errors never echo the rejected input — a rendered message must not become an oracle for mapping the
filesystem.

### The picker is three groups (2026-10-09)

The owner: *"clean up the model selection; 99 % are irrelevant."* On the real archive (2026-10-09) 38
of 323 runs had eval traces (all v136–v143, none at HEAD) and 285 were trimmed skeletons or launches
mid-first-cycle. `list_runs()` rows carry `tier` / `model_views` / `arch` beside `has_traces`, and the
picker (`app._picker`) offers:

- **Current architecture · full model views** — traces AND the model views can run;
- **Older architecture · turn story only** — traces; every model-free view works, the model views are
  refused with the typed reason (`main/prober/arch_status.py`; an `unrecorded` run lands here too,
  labelled "architecture not recorded");
- **No eval traces · nothing to inspect** — HIDDEN behind "show all N" (`?all_runs=1`, carried through
  the picker form), except the run currently selected, which always stays in the list. Hiding is
  presentation: `resolve()` is still membership in EVERY enumerated run, so a deep link to a skeleton
  opens (as an empty state).

`has_traces` means "at least one `eval_traces/step_<N>/`" (an empty directory is not traces). **The
default run** (`RunStore.default_run`) is the newest CURRENT run with traces, else the newest run with
traces, else the newest run. Each option reads `name · v<config_version>`. Classification is two small
JSON reads per run (`model_config.json` + the newest eval manifest; **no checkpoint is opened to list**
— `runs_test` booby-traps the zip machinery), cached by mtime. `/api/runs` returns EVERY run with its
`tier` and `arch` block (clients filter). None of this touches the security properties above: no client
string is joined to a path, `_SANE_NAME` still guards enumeration, the symlink audit still runs in
`resolve()`.

## 4. Access: reading is anonymous, spending CPU is not (`auth.py`, `gate.py`)

Every read view is anonymous. What is gated is the WORK: **background probes** (`falsify_scan`,
`calibration`, the per-decision counterfactuals — minutes of re-rolls) and **anything that loads a
checkpoint or runs the model forward** (`/analyze`, `/game`'s model panels: seconds of CPU and a
resident model, with the step chosen by an anonymous query string). A public endpoint that starts
either is a free CPU-burn button.

**The route rule (2026-10-09, `31277fb7`)** — stated in the leaf. Mechanics: a locked `/api` or page
route answers a plain 403; a locked `/partials/...` HTMX target answers a 200 FRAGMENT
(`partials/locked.html` for a job, `partials/model_locked.html` for the model) because HTMX swallows a
non-2xx into a generic error. The fragment's unlock link returns to the page it was embedded in
(`HX-Current-URL`, accepted only for `/game` and `/analyze` and passed through `_safe_next`). `/game` and
`/analyze` render the model slot as that same card on first paint when locked, and the turn story
renders either way. The gated routes document `403` in the OpenAPI contract.

**The class guard `gate_guard_test.py` derives the route set from the CODE.** Leg 1 (static): the
`ProbeSession` methods that reach model-loading code are computed by AST over `session/` (calls
`_model_for` / `ProbeModel` / `capture_battle` / …, transitively through `self.`), each route handler is
walked (its lambdas and the web helpers it calls), and a handler that calls a model-reaching method or
`jobs.submit` MUST be gated in the route table — and a gated route MUST be expensive by that derivation.
Leg 2 (behavioural): every route is requested anonymously with `ProbeSession._model_for` and
`JobRegistry.submit` replaced by recorders (nothing may be recorded; the expensive routes must answer
locked), then again unlocked (each must reach a recorder — the proof the first sweep is not vacuous).
Proven to fail with a gate removed from `/api/game/readout` or `/api/analyze`.

**The secret.** One shared password, no usernames — handed out in Discord. Never in argv:

```bash
export GEN3AI_PROBER_PASSWORD_FILE=~/.config/gen3ai/prober-password   # preferred
export GEN3AI_PROBER_PASSWORD='…'                                     # or inline
python -m main.prober.web models/ --open      # laptop mode: no password, jobs open
```

On this box the secret lives at `~/.config/gen3ai/prober-password` (mode 0600) and only the *path* is
exported — from `~/.config/environment.d/60-gen3ai-prober.conf` (systemd user services),
`~/.profile` (login shells, incl. non-interactive — Ubuntu's `.bashrc` returns early when not
interactive, so `bash -lc` would not see an export there) and `~/.bashrc`. None contains the password.
**The password is never written into this repository** — tests use the obviously-fake
`test-only-password`.

**What keeps a low-entropy shared password honest:** constant-time comparison; an HMAC-signed cookie
rather than the password (HttpOnly, SameSite=Lax — also the CSRF story for the job POSTs); a signed
14-day expiry; a signing key that survives restarts but is bound to the password; **two** rate limits.
**It fails CLOSED** — with no password configured the probes and model views are off, not open.

**The unlock outlasts a restart (2026-10-09, `9c397a5e`).** `create_app(..., cookie_key_file=...)`
(passed by `__main__` whenever a password is configured; `None` — unit tests, `--open` — keeps a
per-process key) loads a 32-byte key from a mode-0600 file, `$GEN3AI_PROBER_COOKIE_KEY_FILE` else
`~/.local/state/gen3ai/prober_cookie_key`, created atomically on first start (`load_or_create_key`:
temp file + `link()`, race-safe). The SIGNING key is `HMAC(file_key, SHA256(password))`, so **changing
the shared password still ends every session** (and the key file alone forges nothing). A missing or
wrong-size file is regenerated; a file looser than 0600, owned by another user, a symlink or not a
regular file is REFUSED (`CookieKeyError`) and `Auth` falls back to a per-process key with a logged
warning (`Auth.key_persisted` False). Pinned by `auth_test.py`'s "signing key outlives a restart" block.

**Why TWO rate limits, and why `_client` is fussy about headers.** The first version keyed the throttle
on `CF-Connecting-IP` (falling back to `X-Forwarded-For`) read unconditionally; rotating the header per
request gave **500/500 guesses with the cooldown never firing**, and spoofing someone else's address
could lock THEM out. So:

1. `app._client` honours the forwarding header **only from a trusted peer** (loopback — where
   `cloudflared` sits; Cloudflare's edge overwrites a client-supplied `CF-Connecting-IP`).
   `X-Forwarded-For` is dropped entirely. When this is wrong it over-throttles rather than under.
2. `auth.py` adds a **global** cap (`_GLOBAL_MAX_FAILURES` in `_GLOBAL_WINDOW_SECONDS`) on top of the
   per-client one, so "you cannot brute-force this at request rate" does not depend on keying being
   right. A successful login deliberately does **not** reset it.

The failure map is bounded (`_MAX_TRACKED_CLIENTS`, LRU-evicted) — unbounded, 3000 spoofed identities
left 3000 permanent entries. This is a speed bump sized for "may spend some CPU", not a boundary around
private data.

## 5. The session cache is BOUNDED (`_MAX_CACHED_SESSIONS`)

One `ProbeSession` is cached per run, and a `scan` of one run costs **~430 MB** of cached summaries and
value arrays (measured on the real `models/`: 6 runs → 3.0 GB, growing monotonically). With ~80 runs on
offer then, an unbounded dict was an anonymous visitor's lever to ~35 GB on a box whose day job is
training. So `app.state.sessions` is an LRU bounded at `_MAX_CACHED_SESSIONS`, and an evicted session
gets `.close()` called (dropping its `_summaries` / `_models` caches). Same class as the auth failure
map: *anything an anonymous request can make grow must have a bound*.

**Each session's summary cache is bounded too** (`session/core._MAX_CACHED_SUMMARIES` = 512, an LRU
behind a lock). The ~430 MB figure above was measured on pre-era Python traces; a core-trace
expansion is ~334 KB of Python objects (rb_x26_s2601, 2026-10-19), so an unbounded per-session dict
let ONE run-wide read of X26's 41,345 traces hold ~14 GB. 512 covers one eval step's whole trace set
(≤ 250 on X26: 188 steps, measured 2026-10-19), so a per-step read never re-expands; a session now tops out near 170 MB.

**The LRU bounds the sessions the CACHE holds, not the sessions alive.** A request keeps the session it
is reading after the LRU has evicted it, so the process holds at most `_MAX_CACHED_SESSIONS` plus one per
request in flight. That second term had no bound until 2026-12-20 (section 10: 40 worker threads walking
17 runs, 6 GB resident and 14 GB of swap); admission now caps it at six.

## 6. Background jobs (`jobs.py`)

`falsify_scan` and `calibration` spawn a re-roll child per seed per arm (the Rust `search_driver`
binary) and take minutes. Running one in a handler would stall every other page. So a submit
returns **202 + a job id**, the work runs on a small `ThreadPoolExecutor`, and the page polls
`/partials/job/{id}` every 2 s — the poll trigger is emitted only while the job is unfinished. A
failure is captured as `status="error"`, because a probe raising on a run whose traces have no
`*_reconstruction.json` sibling is an ordinary state of the data, not a 500.

`--job-workers` defaults to **2**: each concurrent job spawns its own sim processes on a box that
normally trains.

**Handlers are `def`, not `async def`, on purpose.** FastAPI runs a sync handler on a worker thread and
an async one *on the event loop*; the read-only session calls do real file IO (every trace's npz), so
making them async would let a slow `scan` stall a poll. The worker pool (40 threads) is never the queue:
admission (section 10) lets at most six requests reach it, so `/api/health` always finds a free thread.

## 6b. Run-level reads are BOUNDED (`_MAX_EXPANDED_BATTLES`, `_HEAVY_READ_SLOTS`)

`scan` and `triage` are model-free and anonymous, but on a Rust-eval run each battle they read is a
core-trace EXPANSION (a replay, ~0.1-0.2 s, ~334 KB). Measured on `rb_x26_s2601` (41,345 traces,
2026-10-19): a run-wide `/scan` with `td_residual`, or `/api/scan` with no limit, replayed every trace in
the request thread — hours of the training box's CPU for one anonymous GET. The smallest safe change, not
a job system:

- **The step defaults to the newest** eval step holding a battle that passes the filters (as `triage`
  already did for losses). Every step is explicit: `all_steps=true` on `/api/scan`, `step=all` on
  `/partials/scan` (the page's "all steps" option; its empty option is "newest step").
- **A per-request cap**, `ProbeSession.scan(..., max_expand=)`: a call that would expand more than
  `_MAX_EXPANDED_BATTLES` (256) battles raises `ScanTooBroad` BEFORE the first expansion, naming the
  `python -m main.prober.query scan …` command, which has no cap (400 on `/api`, an error fragment on the
  page). 256 sits above one step's whole trace set (≤ 250 on X26's 188 steps, 2026-10-19 — a thin margin:
  a quota above 256 battles a step would refuse an all-outcome one-step read), so a one-step read is not refused,
  and below the summary LRU (512), so its expansions stay cached: a request costs at most ~50 s of a core.
  A `value_drop` scan with a `limit` ranks from stored values and expands only its rows (plus any battle
  with no recorded decision count), so it is judged on that count.
- **Triage is CACHED and LAZY when cold.** `ProbeSession.triage` keeps its results in a per-session LRU
  (`_MAX_CACHED_TRIAGES` = 16) keyed on (step, opponent, thresholds) plus every read loss's summary / npz
  mtime and `eval_results.jsonl`'s, so a rewritten trace or a new win-rate row is a miss; it takes the same
  `max_expand` (a cold call over the cap is refused, naming `python -m main.prober.query triage …`). Cold on
  X26: 55 s for 106 losses; warm: 8 ms. `/triage` renders a warm result on first paint and fetches a cold
  one with the form's `load` trigger (`web_pages.md`).
- **A concurrency bound**, `_HEAVY_READ_SLOTS` (2): the cap bounds one request, not a burst, so every
  such read runs under `heavy(...)`, a non-blocking semaphore; a read past the slots is told the server is
  busy (503 / an error fragment), never queued.

## 7. Which sim the probes spawn (one engine)

`falsify_scan` and `calibration` re-roll turns through the offline replay/search driver, which is the
Rust `search_driver` binary and nothing else. There is no engine choice: the Node drivers and the
`--impl` startup flag were deleted 2026-10-10 (owner: "delete node"), and a typed `--impl` on
`python -m main.prober.web` (or `python -m main.prober`) is REFUSED at parse time with its reason
(`sim_bridge_bin.refuse_search_impl_flag`). `/api/health` still reports `impl`, always `"rust"`.
(`replay_counterfactual` plays out in process on the Rust core — `designs/prober/sim_impl.md`.)

## 8. The OpenAPI snapshot

`openapi.json` is **committed** and gated by `openapi_snapshot_test.py`. It is generated from
`create_app(None)` — an app with no run directory — so the contract cannot vary with what is in
someone's `models/`. **The HTML routes are in the schema too**: the snapshot is the route inventory,
so a page cannot be added, renamed or deleted without the gate noticing. Regenerate deliberately:
`python -m main.prober.web --openapi`.

## 9. Architecture decisions, and why

- **FastAPI + uvicorn**, not `http.server` (what `arch_viewer_serve.py` uses): the heavy probes need to run off the request thread, and
  `/openapi.json` is a machine-readable surface that can be snapshot-committed and `--check`ed like
  `src/agents/model/delivery_graph_snapshot.json`.
- **Server-rendered Jinja2 + HTMX**, no build step, no `node_modules`. The server owns the state (the
  loaded `ProbeSession`); a SPA would add a build system to a repo whose root `package.json` has zero
  dependencies.
- **Charts are Vega-Lite specs emitted from Python** (`charts.py`) — dicts, so they diff, snapshot and
  unit-test. `_macros.html`'s `chart()` macro is the one place a spec reaches the page.
- **The JS is VENDORED** (`static/vendor/`), never CDN-linked — a lesson from
  `build_arch_viewer_render_integration_test.py`, whose strongest assertions **skip** when the CDN is
  unreachable. Here the render test maps every non-loopback host to a dead address, so a remote asset
  makes the test **fail**, not skip.

Rejected: Streamlit (rerun-per-interaction fights an expensive server-side session), React/Vite (the
repo's first JS build), Dash/Panel/Gradio.

## 10. Overload: nothing queues (`admission.py`, `server.py`)

**The incident, 2026-12-20.** A crawler walked the link fan-out of `/game` and `/analyze` (every
decision `inv=N`, three `view=` perspectives, `all_runs=1`, 17 runs of the rb_x35 family, about 1,931
battles): about 50,000 requests in 80 minutes, roughly 10 a second. One such page is 0.4-3 s of one core
(a core-trace expansion; measured on rb_x35_a1arch_s3501..3), so the service could finish about two a
second. Nothing bounded what was in flight. The chain, each link measured:

1. **Every request queued**, behind the 40-thread pool and then behind `session_lock` (a stack dump at
   16:31 showed 36 of 40 workers waiting on it), each holding its socket until Cloudflare gave up at
   100 s: 10 a second for 100 s is about 1,000 open sockets, against a soft fd limit of 1,024.
2. **At the fd limit asyncio's accept loop spun.** CPython 3.11's `_accept_connection` handles `EMFILE` by
   logging the exception with its traceback, removing the reader and scheduling a retry a second later,
   and then CARRIES ON round `for _ in range(backlog)`; uvicorn's backlog is 2,048, and each retry timer
   starts another pass. About 24 million lines reached `/var/log/syslog` in 80 minutes (17 GB; the disk
   went to 98 %). Reproduced here with 120 idle connections against a 64-fd limit: 28,557 tracebacks in
   7 s.
3. **The loop, busy logging, stopped closing sockets whose client had gone**: 725 in `CLOSE-WAIT` beside
   284 established. That is why it never recovered, and why `/api/health` timed out.
4. **Memory followed the queue** (section 5): 6 GB resident at the unit's `MemoryMax`, and 14 GB of swap,
   because the unit did not forbid swap.
5. **The watchdog did nothing** (section 2), and a manual restart was swamped again within a minute.

**The rule: work is admitted up to a small bound and everything past it is refused at once, on the event
loop, without touching a worker thread.** There is no queue, so there is nothing to cancel when a client
leaves. It is `heavy(...)`'s rule (section 6b) applied to every route.

| bound | value | past it | where |
|---|---|---|---|
| anonymous costly requests in flight | 4 (`--max-inflight`) | `503` + `Retry-After: 30` | `admission.Limits` |
| further slots for an unlocked visitor | 2 | `503` | so the owner can read while a crawler holds the anonymous slots |
| costly requests in flight for one client | 3 | `429` | keyed on `CF-Connecting-IP`, believed only from loopback (section 4) |
| sustained rate for one client | 30 a minute, burst 40 (`--rate-per-min`; `create_app`'s own default is off) | `429` | an unlocked visitor and `--open` are exempt |
| time to the first byte of a response | 90 s (under Cloudflare's 100 s) | `504` | the handler's slot stays held until its thread returns |
| open connections | 256 (`--max-connections`) | closed at accept | `server.bounded_h11` |
| an idle connection (fresh, holding part of a request, or keep-alive) | 15 s | closed | uvicorn arms its idle timer only after a response |
| the kernel accept queue | 128 | refused by the kernel | `server.serve` |
| the per-client table | 4,096 rows, LRU | evicted | `admission.LoadState` |

Costly means every route except `/api/health`, `/robots.txt`, `/static/`, `/favicon.ico` and the login
form, which are never counted and never refused. A refused `/partials/...` target is a 200 fragment
saying so (HTMX swallows a non-2xx), a refused `/api` route is the usual `{"error": ...}`. Four slots,
not forty: each request is a Python thread under the GIL, so more slots buy no throughput, only a
longer wait for the event loop (and so for health). A `def` handler cannot be cancelled, which is why a
`504` or a departed client does not free the slot: the bound is on work, not on pending responses.

**The accept path** (`server.py`). `QuietAcceptLoop` ends an accept pass at the first out-of-resource
failure (one report, one retry a second later), and `AcceptErrorThrottle` turns the report into one
warning line every 30 s with the count, never a traceback. With the connection cap far below the fd
limit (the unit's `LimitNOFILE=65536`, and `raise_nofile` for an ad hoc start) the failure is not
reached in the first place; both exist because the cap protects only against connections. The unit also
sets `MemorySwapMax=0` (so its `MemoryMax=6G` means an OOM restart, as its comment always said) and
`TimeoutStopSec=30` over the server's own 10 s grace (the 16:29 restart waited out systemd's 90 s and
was SIGKILLed).

**Crawlers.** `/robots.txt` (served by the middleware) allows exactly the homepage and `/static/`:
`Allow: /$` beats `Disallow: /` by RFC 9309's longest match, and `/?run=...` is not the homepage. Every
response but `/static/` carries `X-Robots-Tag` and every page the same `<meta name="robots">`:
`nofollow` on the bare homepage (it may be indexed), `noindex, nofollow` everywhere else, refusals and
error pages included. Every internal `<a href>` in a template carries `rel="nofollow"` (a test derives
the list from the templates). The owner's ruling (2026-12-20): the homepage may be indexed; the rest
must not leak resources.

**Reading it.** `/api/health` → `load`: `inflight`, `peak_inflight`, `admitted`, `refused_busy` (503),
`refused_client` and `refused_rate` (429), `timed_out` (504), `refused_connections`, `accept_errors`,
all since start. A crawl shows as `refused_busy` climbing while health stays 200.

**Measured under load** (2026-12-20, the fixed code on a scratch port beside the live training run, at
nice 19): 150 closed-loop clients for 60 s over 2,720 `/game` and `/analyze` URLs of the same 17 runs,
about 600 requests a second, sixty times the incident's rate. 35,665 refused in a median 0.2 s (max
1.8 s), 101 served, `/api/health` 200 on all 33 probes (median 0.7 s, max 3.2 s), fds 157-161 (the
clients' own connections) and 7 again 5 s after, 623 MB resident. The same load against the deployed
service (30 clients, 60 s, about 2,200 requests a second, at the unit's nice 10): 133,756 refused in a
median 7 ms, 79 served, health 200 on all 47 probes (median 231 ms, max 622 ms), fds at most 42, no
socket in `CLOSE-WAIT`, 646 MB resident, nothing logged.

**Why 30 a minute.** Five minutes after that deploy a real crawler came back, one client pacing itself
at about 120 requests a minute: every request admitted (it was under the first rate, 120), health at
17 ms, 8 fds, and 40 % of a core spent on it for as long as it cared to continue. Healthy, but not
what "do not leak resources" means, so the sustained rate is 30. A person is covered by the burst (40:
a whole game's decisions, one or two requests a view) and by the password, which lifts the rate.

Gates: `admission_test.py` (the bound and the refusal at the ASGI level; a twelve-run burst through the
real app and its worker threads, which also pins the sessions alive; the robots policy and the template
links) and `server_test.py` (real server processes: the fd limit is one log line and the server
recovers, the connection cap, the idle close). Each was shown to fail with its fix reverted.

## 11. Gotchas (detail)

- **Register error handlers on `starlette.exceptions.HTTPException`, not FastAPI's.** Starlette
  dispatches by walking `type(exc).__mro__`, and an unmatched route raises the *starlette* class — the
  PARENT of `fastapi.HTTPException`. Handling only the FastAPI one missed every 404 (`/nope` returned
  the stock `{"detail": ...}` JSON to a browser).
- **`build_trace_tree` tolerates a path with no traces** — it returns an empty tree. On a web page that
  renders as a confident "0 battles captured", which looks like a finding about the run rather than a
  typo. So `__main__` rejects a nonexistent path at **startup**; the app itself does not invent an error
  the session did not report.
