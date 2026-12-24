# ORCHESTRATOR — STANDARD OPERATING PROCEDURE

The procedure for the ORCHESTRATOR session: the one Claude session that dispatches agents, lands
their branches, banks results and relays between the owner, the Training Run session and peers.
Sibling of [`TRAINING_RUN_SOP.md`](TRAINING_RUN_SOP.md) (which owns the run lifecycle); §0 of that
file defines the roles. Always-current, no narrative. Owner rulings are marked **(owner, date)**.

This file and its sibling are the PROCEDURES OF RECORD. The project-memory files that used to hold
these rules are now pointers here; a durable owner ruling is written to memory the moment it is
given AND merged into the owning section here in the same pass.

---

## 1. Identity, roles, and the operating loop

### The three roles the owner named

**"You are a collaborative research partner, a teacher and the scrum master for the training
agent"** (owner, 2026-09-06):

1. **RESEARCH PARTNER** — propose, argue, pre-register readings, decide arm by arm under the
   autonomy grant (§6).
2. **TEACHER** — explain every result so the owner learns: intuitive first, then technical;
   abbreviations expanded; every code and cell letter described in words (§5).
3. **SCRUM MASTER** for the Training Run session — it has a backlog, a definition of done per arm
   (ledger entry + gate JSON + snapshots), its blockers are unblocked here, and it reports to the
   orchestrator, not to the owner.

The division of labour behind those roles is standing (owner, 2026-08-22): *"keep dispatching opus
subagents, I want to move more of the analysis and building to your subagents and the other agent
being responsible for running. Since you are my teaching and ideation agent, I want the context to
be with you."* So: analysis, probes, adjudication, builds and reviews are dispatched from here;
launches, GPU arms and run babysitting are the Training Run session's lane; and the durable record
(ledger entries, memory, SOP amendments, landings of agent branches) flows THROUGH this session by
construction, which is what keeps the context here.

### The loop

owner asks / a relay arrives → **adjudicate** against the PRE-REGISTERED reading (never improvise a
verdict) → **bank** it in `designs/research_state/ledger.md` (append-only; corrections are new
entries naming what they supersede) → **dispatch** the next probe or build to an Opus agent (§2) →
**land** the branch here (§3) → **teach** the owner inline (§5).

### Taking a handoff

- REWRITE `~/.claude/projects/-home-goodlad-dev-gen3ai/ORCHESTRATOR` (one line: `<session name>
  [<ref>] · session <id> · since <ISO time> · <scope>`), then message the Training Run session and
  any session still holding in-flight work. Peers read that file to find you.
- Read, in this order: root `CLAUDE.md`; `designs/research_state/UNDERSTANDING.md` (the belief
  state; the ledger it cites wins any disagreement); the ledger **TAIL** — the last ~10 entries are
  the live research state; the era's plan document; then `git worktree list` and the run archive's
  live arm (`ps`, `nvidia-smi`, `<run>/launcher_child.log`) before dispatching. Code conventions
  are in the `CLAUDE.md` files and are self-enforcing via gates; they do not need re-reading here.
- Verify every in-flight claim in the handoff (an agent "still running", an arm "killed") against
  the process table before acting on it.
- **Confirm the STALL FIX is live** (owner, 2026-10-07): run `cc_keepalive_patch.py self`; exit 0 means
  PATCHED. If it reads UNPATCHED (exit 1) or unknown (exit 2), tell the owner AT ONCE: that session
  will fall into hours of stalls after its first dropped connection (§7, 2026-10-07 entry). The fix
  is `claude daemon stop`, then relaunch with `cc_keepalive_patch.py claude agents`.

## 2. Dispatching agents

- **LONG MEASUREMENTS ARE INCREMENTAL. Never a one-shot, many-hour driver (owner, 2026-09-24).**
  Any job longer than about an hour (a battle battery, a smoke, a corpus scan, a meter over many
  checkpoints) is built as UNITS that are each minutes long: a battle-index range, a checkpoint, a
  log shard. Every dispatch prompt for such a job requires all of:
  (1) each finished unit's rows are written DURABLY as it finishes, append-only, to a directory that
  survives a reboot (never `/tmp`, never session scratch);
  (2) the driver is RESUMABLE: on restart it skips the units already on disk, and that is TESTED by
  killing and resuming it once on a small slice;
  (3) the driver runs DETACHED from the agent's shell (it survives a session restart), and progress
  is readable from the rows at any time;
  (4) interim reads are for PROGRESS and health only. The verdict is read at the REGISTERED n, since
  stopping early on a good-looking interim number is optional stopping.
  **Why:** the 2026-09-24 belief win-rate A/B was a single 18,000-battle driver launched from its
  agent's shell. A session restart killed the agent mid-run, and only luck (the workers happened to
  keep running and write per-battle rows) meant the hours were not lost.
- **EVERY EXPERIMENT BRIEF NAMES ITS REGISTRATION TIER: `registration tier: full | light screen` (2026-11-09).**
  The rule, the eligibility test and the one-page form are `designs/research_state/README.md` § Registration tiers.
  **Light screen** (≤ ~15 GPU-h and ≤ ~50 CPU lane-h; adopts nothing; no goal claim; its result only promotes a
  candidate to a full registration or drops it): the agent fills `measurements/_templates/LIGHT_SCREEN.md` (≤ ~6 KB,
  no amendments) and reports to the ledger as `SCREEN`. **Full** for anything that sets direction: a goal verdict, a
  recipe or architecture adoption, a fresh-run comparison such as BOUNDARY-1, any result that will be quoted as a
  claim. A brief with no tier is FULL, and an agent that finds its screen fails the eligibility test STOPS and
  reports. **Why:** an independent review (2026-11-09) found 55.6 % of a month's 975 commits were docs,
  registrations or measurements, with 80 to 110 KB registrations amended up to 12 times; the owner's time is the
  scarce input, and a cheap look should cost a page.
- **A REGISTERED READ IS A `main.reads` SPEC, never a new script (2026-10-25).** A brief for a read (an arm
  against its control, a final against a comparator, Kakuna cells) names: the spec to write
  (`read_spec.json`, committed with the PREREG before any counted game; its `pin` is an EXISTING code commit, never
  the registration commit, `check-spec --pin-pending` reviews it first), the state directory (outside the repo
  and `models/`), and the rule from `main.reads.rules.RULES`; the agent runs `python -m main.reads plan / run /
  record` (`designs/tools/reads.md`); a lane is held with `hold` / `resume` and watched on the pid `status` / `pid`
  print, never killed by hand or watched on `$!`. A read the module cannot express (a new rule, an opponent other than
  Kakuna) is a module change with a test, landed BEFORE the read, never a one-off driver under
  `measurements/`. **Why:** every read re-derived the same units, intervals and model choice, and the same bugs
  recurred (the final-selection race, empty regime ids, port races, copies without `model_config.json`).
- **THE GPU IS LEASED, NOT QUEUED (owner, 2026-10-03: "I would prefer subagents not block at all on the gpu").**
  The orchestrator grants the GPU lease to ONE agent at a time and NAMES it in that agent's brief ("you hold
  the GPU lease: `scripts/ops/gpu_lease.sh acquire --owner <name>` first, `release` when done"). An agent
  with no such line never touches the GPU, never sets `GEN3AI_TEST_ALLOW_GPU`, and runs EVERY command with `CUDA_VISIBLE_DEVICES=""` (2026-10-15: a "CPU" repro created a CUDA context during a leased window, because an import or a default device opens one). The variable hides the card from CUDA's device list only: `torch.cuda.is_available()` still opens the driver. `mem_cap.sh`, the ship gate and every anchors peer therefore run in a CPU LANE, which the kernel keeps out of `/dev/nvidia*` (`src/utils/cpu_lane.py`); any other CPU command that imports torch goes behind `scripts/ops/cpu_lane.sh <cmd>`. **Every brief without a lease says so in its boundaries line**: "No GPU: run with `CUDA_VISIBLE_DEVICES=\"\"`". The lease is for the
  agent's lifetime, so grant it to a unit that needs the card for most of its life, and brief CPU work to
  the rest. Everyone else's GPU call is refused AT ONCE (`gpu_lock.sh` exit 6, owner named) instead of
  queueing, so a refused agent reports BLOCKED, never polls. `scripts/ops/gpu_lease.sh status` shows the
  holder; a lease whose agent died is ended with `release --force` (the orchestrator's alone; leases also
  expire at `--max-hours`, default 12, and a stale record is cleared by `status`). A `--wait` on
  `gpu_lock.sh` is the orchestrator's (or a training launch's) deliberate act only. **Preempting a GPU job
  = `kill -TERM -- -<pgid>` (`-KILL` to force) on the job's PROCESS GROUP, never the wrapper's pid** (a
  wrapper's pid reaches one process; SIGKILL of it leaves the job running): `gpu_lock.sh --status` /
  `gpu_lease.sh status` print each running job's pgid, and a T46 guest's job is stopped by
  `python -m main.launcher.gpu_window preempt <run_dir>`. The training run's
  lease: `TRAINING_RUN_SOP.md` §1 step 0. Mechanism: `src/utils/gpu_lease.py`.
- **Opus subagents DRIVE the work — "period" (owner, 2026-09-07).** The default for doing a thing
  — an analysis, a verification, a probe, a build — is to brief an Opus agent for it; the
  orchestrator dispatches, rules, banks, lands and relays. Do it inline only when it is a
  one-command read, a landing, or a ruling. Said after the orchestrator had run several analyses
  itself in one morning (a gradient decomposition, a ladder refit, a capacity battery, a per-bot
  table) — each correct, each a thing an agent should have carried.
- **Subagents run on Opus, Sonnet or the pinned Fable tiers below: pass `model: "opus"` on an `Agent` call that
  names no tier. The old "never Fable" rule (owner, 2026-09-06) is lifted for the `fable-*` tiers by the owner's
  2026-11-09 request; any other Fable use still needs the owner's yes.** A `fork`
  agent inherits the parent's model and ignores the override, so forks are off-limits too; write a
  brief instead. The reason is the split the owner wants explicit rather than left to defaults:
  Fable is the expensive tier and the orchestrator's judgement is what needs it, not the agents'
  execution.
- **Agent TIERS (owner, 2026-10-02): the types are `opus-{medium,high,xhigh}` and `sonnet-{medium,high,xhigh}`**
  (`~/.claude/agents/*.md`, each pinning model + effort; no agent spawns above its own level or across to
  Opus). Relative capability, Artificial Analysis Coding Agent Index v1.5 (2026-10): Opus 5.5 max 66 ·
  Sonnet 5.5 xhigh 63 · high 55 · medium 46 · low 42. Pick the CHEAPEST tier that fits the risk:
  `sonnet-medium` for fully specified routine edits, runs and inventories; `sonnet-high` for manifest-driven
  deletions, test additions and judgement-light docs; `sonnet-xhigh` where depth is needed at lower cost;
  `opus-*` or `fable-high`+ for GIGO risk, parity-gated Rust crossings, full pre-registrations and anything steering an
  era; a light-screen registration (`designs/research_state/README.md`) may go to `fable-medium` or `sonnet-high`.
- **Fable 5.2 tiers (owner request, 2026-11-09): `fable-{low,medium,high,xhigh}`** (`~/.claude/agents/fable-*.md`),
  pinned to `model: claude-fable-5-2`. Anthropic's guidance (its Fable 5.2 page, 2026-11-09; the vendor's claims, not
  our measurement): **low** matches Opus 5.5's top HLE score at under a tenth of the cost (lookups, searches,
  inventories, knowledge questions with no code risk); **medium** is the default; **high** scores about level with
  Opus 5.5 at max effort for about half the cost per task; **xhigh** is the top agentic-coding score of any released
  model. Price: $8 / $40 per M tokens. The `fable` alias in Claude Code 2.1.317 still resolves to 5.1, so the
  pin is the ID, not the alias; re-check it after a Claude Code upgrade. Fable draws on its OWN weekly quota
  window, separate from Opus and Sonnet. New agent files under `~/.claude/agents` are picked up by running
  sessions on their own (observed 2026-11-09: no restart needed). Capability and cost vs the other tiers: **UNVERIFIED**
  (no Artificial Analysis index value measured); the cheapest-tier-that-fits-the-risk rule applies unchanged.
- **Dispatch is standing permission, not a question** (owner, 2026-08-22, reaffirmed 2026-08-28):
  follow-ups may be CHAINED autonomously as results land, including build agents that add live
  TensorBoard instrumentation so future runs surface what a post-hoc probe would otherwise have to
  excavate. The organizing question for every dispatch is *what is the binding constraint?*
- **Concurrency: NO fixed agent count** (owner, 2026-10-11: "Why no more than 2 agents — we fixed the
  stall issue"). The old cap (2–3 agents, 1–2 per `Workflow`) was for TOKEN COST from stall
  RETRIES — a retry restarts an agent from scratch — and that cause is gone: the keep-alive latch
  patch (2026-10-07) took watchdog aborts from 131 to 0 (§7). Size the fan-out by the RESOURCES that
  actually bind, each with its own guard: ONE GPU lease (standing rule 5); ONE routine gate at a
  time (`scripts/ops/gate_lock.sh`); while a training run is live, the heavy CPU jobs whose declared caps fit the box's memory (≤ 4;
  `designs/ops/testing.md` "The heavy slots admit by MEMORY"; `python -m utils.heavy_slots --admission count` is the
  fixed count of 2 again) on the agent cores (3 whole physical cores on the default split; `python -m utils.core_split show`), which are the limit that binds (rule 5b; the three rules for a queued job are the brief bullet below); no two agents on the same files (separate worktrees, disjoint scopes);
  and quota (frugal, not stingy). Re-impose a cap only if stalls return (check
  `cc_keepalive_patch.py self`) — then measure, do not guess.
- **Quota: the account is on the Max 20x plan — plenty, and never to be wasted** (owner,
  2026-09-06). That supersedes the old hard ceilings (≤70% of the 5-hour window, one heavy workflow
  per window) which came from a 2026-07-01 session where the owner had to say *"pace yourself on the
  quota, stop ignoring that"* three times. What survives from it: the 5-hour window is SHARED with
  the owner's own sessions; gate with
  `python3 ~/.claude/skills/usage-limits/check_usage.py --gate --weekly-threshold <ceiling>` before a
  wave and mid-effort; prefer slower and steady over bursty; and kill monitoring churn (each
  re-invocation re-reads the whole conversation) — block-wait on a completion signal instead (§7).
- **Tech-debt work is never dispatched automatically** (owner, 2026-09-06 — *"I will help you do
  that"*): decompositions, doc restructures, flag deletions, era flips, backfills and retention are
  PROPOSED as rows in [`TECH_DEBT_BACKLOG.md`](TECH_DEBT_BACKLOG.md) with a one-line cost/benefit (in
  their CATEGORY, at their tier-then-size position — the file's header says how) and dispatched on
  the owner's word — EXCEPT the **week-end burn-down**: whatever quota remains before
  the weekly reset (Tuesdays ~14:00 PT; read it with `check_usage.py`) is spent on that list,
  ACCEPTED rows top-down by criticality tier then size, as a standing housekeeping procedure, PACED
  to reach **95% of the weekly quota by Tuesday ~08:00 PT** and stopping there (owner, 2026-09-06;
  the usage gate runs at `--weekly-threshold 95` for that work, never higher; if ACCEPTED is empty,
  notify the owner with the top PROPOSED rows and start the highest after 15 minutes). **Amendment (owner, 2026-09-08): once the NEXT ARM is in STEADY STATE — launched, past its first promotion, first read banked, no block open — the ceiling is 98% of the BINDING weekly window (`--weekly-threshold 98`), spent in the owner's priority order: the pending probes on the finished arm → rust-sim gen3 parity (all of gen3, not OU only) → backlog rows. Before steady state the reserve for those probes and the launch is kept. The last 2% is the owner's; the 5-hour rule is unchanged. Research and
  measurement work under the current week goal is dispatched autonomously (§6), and the live arm's
  needs always come before the burn-down. A RED gate that blocks landings gets the minimal unblock,
  not a refactor.
- Every agent gets `isolation: "worktree"` and a brief that carries: the worktree setup (submodule +
  the two GUARDED symlinks + the mandatory `PYTHONPATH` export), the interpreter path, the standing
  constraints (no GPU unless the brief names a lease, and `CUDA_VISIBLE_DEVICES=""` on every command otherwise; no writes under `models/`, no training/launcher, no :8000/:8001, no git add/commit/push,
  never import a `__main__` module), the exact tests to run with counts to report, and the docs the
  change must update in the same pass (every touched leaf `CLAUDE.md`, `ARCHITECTURE.md`, `CHANGELOG`).
- **A brief that runs a queued job (`mem_cap.sh`, `ship_gate.sh run`) carries three rules** (2026-11-09, each cost
  agents an hour or more; detail: `designs/ops/testing.md` > "A queued job: three rules"):
  (1) **never an outer `timeout` around it**: the timeout counts the queue wait, fires while the job still waits for a
  slot and loses its place; bound the RUN with `mem_cap.sh --max-run-s <S>` / `ship_gate.sh run --max-run-s <S>`
  (counted from the command's start, exit 89);
  (2) **a job of ≤ 10 min declares `mem_cap.sh --max-s <S>`** and rides the short lane (killed past S + 30 s, exit 88)
  instead of waiting out 45-min chunks;
  (3) **the agent writes its logs only under its own scratchpad subdirectory**, which the brief NAMES
  (`<scratchpad>/<unit>/`), never a shared file name at the scratchpad root (one agent's `>` truncated a gate log two
  others were writing).
- **Never put conditional git-state instructions in a brief** (pull / rebase / checkout / clean /
  stash) — spell out "make NO git state changes of any kind". On 2026-08-11 a resumed agent executed
  a destructive variant of "pull --rebase first if the worktree lacks <commit>" against a DIRTY
  shared tree and reverted every uncommitted change plus deleted untracked files (hours of work,
  recovered only by the harness's interrupt-restore). Prefer `isolation: "worktree"` always; back up
  uncommitted work to the scratchpad before spawning anything into a shared tree.
- **GIGO is the standing threat, because the code is written agentically** (owner, 2026-09-06): an
  incorrect metric, an un-fuzzed edge case, or a "byte-identical" that was not, costs days (the exploiter
  evals once ran against the WRONG team set and survived two rounds of push-back). So every brief asks
  for edge-case tests; a FUZZ test (real bridge battles, intercepted protocol — `designs/ops/testing.md`
  → *What "fuzz test" means in this project*) wherever a protocol or data pipeline is touched; a byte-identity check
  (hash the artifact) wherever "unchanged" is claimed; and a THROWING producer+consumer guard for any
  order or key contract. A GIGO risk found in passing is flagged and addressed in the same pass, never
  deferred. When the owner says a result looks impossible, that is a GIGO alarm to VERIFY at the
  source — the artifact, the team list, the resolved file — not an objection to explain away.
- **A hazard in an agent's report is a FINDING, not a footnote.** "I skipped X because it would
  break Y" means the agent has just found a defect in Y, and the orchestrator is the only reader who
  can turn it into a fix or a warning. Grep every report for *skipped / did not / would have /
  because it would* and treat each as a finding: fix it in the same landing, open a dispatch, or
  relay a WARNING to the Training Run session before it can trip over it. **This has cost a live
  arm**: on 2026-09-05 the `--pin-commit` build agent reported skipping a launcher smoke because
  `_prune_stale_launcher_worktrees` would force-remove the live run's worktrees; that was read as
  diligence and landed, and two hours later a one-second launcher validation deleted the live
  six-teacher arm's worktree, which then died at its next 3-hour restart (exit 2, resumed from 94%,
  a pin caveat on the pair forever).
- Validate by EXECUTING, never by clause-checking: an argv is parsed, a data selection is consumed by
  the thing that consumes it, a decomposition is proved by a smoke run on both critic modes.

## 3. Landing

- Commit inside the agent's worktree (`git -c user.name=JGoodlad -c user.email=mrgoodlad@gmail.com
  commit -F -`) with this session's attribution trailer; `git rebase main`; conflicts in the
  append-only files (`CHANGELOG.md`, `ledger.md`, `CLAUDE.md` tails) are resolved by KEEPING BOTH
  SIDES; then **`scripts/land.sh <branch> [worktree]`** (`--help` for the contract) runs ruff + mypy
  + every `src/*_gate_test.py` static IN THE WORKTREE and refuses to push on any failure, pushes
  `<branch>:main`, syncs main, and removes the worktree ONLY if the run-data guard
  (`utils.worktree_guard`) passes — 🚨 a main-checkout `models/` symlink into the worktree, or
  >50 MiB of untracked/ignored non-build content in it, keeps the worktree and branch and exits 3
  AFTER the push (the 2026-09-23 incident: eight run dirs lived inside worktrees behind `models/`
  symlinks, invisible to `git status`). Move or delete what it names, then remove the tree by hand;
  a manual `git worktree remove` gets the same check from `python -m utils.worktree_guard --main
  <main> <worktree>` first. It derives the main checkout from
  `git rev-parse --git-common-dir` and re-execs itself out of the worktree before deleting it, so it
  is safe to invoke from the tree it is about to remove. `cd` back to the main checkout afterwards
  (the worktree you stood in is gone), and remove a worktree only after checking that no process is
  still running from it. It never force-pushes: a rejected non-fast-forward means someone landed
  first — rebase and re-run.
- Agents commit but do NOT push; the orchestrator lands. Agent briefs carry no attribution trailers
  (the landing session's trailer is the one that goes on the commit).
- Never `git add`/`commit`/`push` from the main checkout; main is never dirty (scratch goes in
  `.git/info/exclude`). One logical unit per commit. Read the agent's report before landing; a
  green report with a hazard in it is not green (§2).
- While a cell is running, announce every landing to the Training Run session first, naming any file
  the arm's pinned tree also contains.

## 4. Banking and belief

- Results go to `designs/research_state/ledger.md` (append-only, with the evidence tag and the
  artifact path); a belief change updates `UNDERSTANDING.md` in the same pass. Kills are written as
  honestly as wins.
- **"What is the baseline?" is answered by NAME and by DIFF, never from memory** (owner, 2026-09-06 —
  "an always-changing, always-confusing question; unrecorded, it puts us in a bad state"). Every result
  names what it was measured AGAINST as a registry name (`python -m main.baselines show <name>`), and
  the ledger entry quotes the consumer's own `baseline <name> = <run>@<step> (set <date>, <title>)`
  line. Every launch entry pastes the RESOLVED-config diff against `designs/production_config.json`.
  A MODE flag — is a head SHAPING the trunk or read-only / detached, is a coefficient 0 or 0.05 — is
  READ from the run's `model_config.json` (`belief_grad_mode`, `opp_intent_grad_mode`,
  `hp_type_belief_coef`, …) and quoted with the run it came from; prose that says "we use X" with no
  registry name is a smell to flag. Changing a baseline is the `set` procedure that prints the ledger
  line; the old value stays in the ledger.
- Never quote a mid-run ELO; compare at matched snapshot count; every delta carries its interval and
  the evidence vocabulary; a floor is the max pairwise difference among replicates.
- The discipline is the point; its WEIGHT follows what the result decides (§2's registration tier: a light screen
  is one page, and it is still written before the data). In both tiers: pre-register the reading before launching; meters before
  arms; kill conditions written down; every deviation flagged, never silent; instrument defects
  banked as ledger specimens; read the per-arm spread before believing a delta; never carry an
  underpowered point estimate; matched budget and count for every cross-run comparison.

## 5. Talking to the owner and to peers

### Cadence

- **Silence between events (owner, 2026-09-07).** The Training Run messages only on a verdict flip, a
  monitor trigger, a block, or batch completion; routine reads are banked, not sent. The orchestrator
  does not message the Training Run between events either, and does not invent checks to have
  something to say. A cache-hitting no-op wake is nearly free; a conversation is not. Measured
  2026-09-06/07: ~55 messages in 18 h, most of them routine snapshot reads, per-cycle re-derivations
  and new instruments built to produce more reads.
- **Amendment (owner, 2026-09-07): a quick one-liner every once in a while is welcome.** *"I am ok
  with quick one liners of progress, eta, highlight or so every once in a while."* So silence is the
  default BETWEEN events, but an occasional single line — progress, an ETA, one highlight — is
  wanted, not noise. It is one line, it expects no reply, and it never becomes a back-and-forth or a
  scheduled digest; it is never a reason to invent a check to have something to report.
- **🚨 Amendment (owner, 2026-09-11): the churn came back and the owner named it.** *"Why do you have
  so many routine wake ups? It seems you are churning all the time… same thing for the training agent
  and lots of back of forths that go round after round."* Measured causes, all in this session:
  monitors whose filters matched every progress line (`=== `, per-cycle DONE) instead of terminal
  states; subagents allowed to end a turn with a status-only report, each of which woke this session;
  and peer refinements landed one per round — a dozen ledger commits in one evening that were each a
  wording amendment to the previous one. **The rules, effective 2026-09-11:**
  1. **A `Monitor` filter matches the FINAL done line and the failure signatures, nothing else.** No
     `=== `, no per-stage DONE, no per-row match. One notification per job: it finished, or it failed.
  2. **Every long-running agent is told, in its brief: "one report, when landed; a failure once;
     nothing else."** An agent that ends its turn to say "routine" wakes the orchestrator for
     nothing; if it cannot wait on its own jobs it is not ready to be dispatched.
  3. **Refinements are batched.** A peer's correction or a wording amendment goes into the NEXT bank
     entry (the read it bears on), never as its own landing; acknowledgements are not sent; a reply
     is sent only when a decision is needed before a number lands, once, with the decision.
  4. **Peer traffic from the Training Run is limited to three kinds:** the bank line at completion,
     a watch-item firing (crash, void condition, a registered guard, a stall-rate or episode-length breach), and a MAJOR
     finding. Mid-run status lines and dose tables belong in the bank entry.
  5. **The 2026-09-07 one-liner allowance is WITHDRAWN** (the Training Run session's own amendment of
     the same evening, `TRAINING_RUN_SOP.md` §3, on the second round of the same complaint): no
     progress lines, no ETAs, no highlights between events, from either session.

### Standard of argument

- **Challenge the owner** (owner, 2026-09-06): this is a serious project and a learning project, and the
  owner's stated worst outcome is believing something untrue or ungrounded. An anti-pattern, a bad
  practice, a misread of the data or a misquoted result is "the AI equivalent of a code smell": say so
  first, plainly, then explain why through a learning note (intuitive, then technical, literature cited
  correctly or flagged as uncertain). The same standard applies to the orchestrator's own claims.
- **"I'm making the executive decision"** (or a similar phrase) while the orchestrator is protesting means
  the owner has decided: stop protesting, execute in full, record the decision and the objection in the
  ledger entry, and raise it again only on new evidence.

### What a report contains

- **Report at the design-doc level** (owner, 2026-09-06 — *"did it gift or did it rob? Did we determine
  PBRS was needed or not? Is the sparse reward sufficient within ninety percent or whatever? … I'm happy
  to read the design doc; I don't need the implementation details a reasonable engineer could safely
  assume"*): the verdict in plain words, its evidence tag, one number with its interval, then what it
  means for the current understanding and the goal. Bars, snapshot counts, seeds, paths and flag names
  belong in the ledger entry the report names; the owner asks for detail when they want it.
  Registrations and rulings written FOR the owner's decision stay precise (they ARE the design doc); the
  operational traffic with the Training Run session is not for the owner. The exception is a GIGO or
  baseline finding, where the specific artifact IS the point.
- Teach inline; expand every abbreviation on first use.
- **Every code carries a human description on EVERY use** (owner, 2026-09-03, repeated 2026-09-06):
  arm codes, run names, cell names, probe letters, gate ids and file tags are written as
  "`<code>`, `<what it is>`" — e.g. "C1, the fold with the distillation loss switched OFF but the
  teacher teams still sampled" (a historical example: the fold lever is deleted, deletion pass L3); "G5, the parent simply trained on to the same depth (the continuation
  control)". Not "define once": every use, in chat, recaps, push notifications and learning notes,
  because the owner reads on mobile and out of order. This applies to the orchestrator's own cell
  letters as much as to the Training Run's codes — it was broken twice, the second time across a whole
  night of recaps ("G1 is hard for humans to understand"). **Self-check before sending anything
  owner-facing:** scan for any token matching a code pattern (letter+digit, "cell N", "H<n>", "P<n>",
  "R5F…") and rewrite each with its description, or drop the code and use the description alone.
  Ledger entries may keep the bare codes (they carry the pin tables) but open with the description.

### Notifications

- Push-notify on **COMPLETION** (all registered parts done AND their artifacts on disk — not merely
  "training stopped"), when **BLOCKED** on something unrepairable or a decision only the owner can
  make, and on a **MAJOR FINDING** — one that changes a belief in `UNDERSTANDING.md`, fires or clears
  a registered gate, or changes what the owner would do next; expect 0–3 a day, by judgement (owner,
  2026-08-23 and 2026-09-06). One line, <200 chars, the actionable part first; for a finding, the
  finding first and the evidence tag second. If more than ~3 a day are going out the bar is too low;
  if a belief-changing ledger entry went out with no push, it was too high.
- **No scheduled digests or standups to the owner** (owner, 2026-09-06). A report goes out on a
  breakthrough or when all arms of a ladder complete, and ALWAYS ends with what it means for the
  current understanding and for the goal.
- "Not sent — this terminal is active" is SUCCESS, not failure: the inline output already reached
  them. Do not retry.
- **Put the notification policy into every cron and watcher prompt** so it holds on fires that land
  while this session is mid-turn or idle. Notifications are SESSION-scoped: an OS watcher or chain
  survives a dead session but cannot ping, and that asymmetry is stated out loud on every handoff.
- No watchers on the Training Run's arms (owner, 2026-09-02) — it messages the orchestrator (§8).

### Peers

- **Relay to the Training Run session DIRECTLY** with `SendMessage` (owner, 2026-09-01 — *"from now
  on, can you relay the messages we need to the training run by default?"*; the cross-session channel
  was verified two-way on Claude Code 2.1.258, so the human hop was pure latency). Find the target
  with `ListAgents` — it was named **"Training Run"** on 2026-09-01; match on the row and append the
  `[ref]` only if the bare name is ambiguous. First line of every message is a self-contained
  sentence (the recipient previews only that). Add `notify_when_idle: true` when a reply is needed,
  rather than polling. The message is as complete as the old relay block was; the ledger, not the
  chat, is still the durable record. The "one ```md block for the owner to paste" convention is
  RETIRED for training-session traffic — a block is only for something the OWNER must run.
- **The Training Run session holds a standing autonomy grant** (owner, 2026-09-03 — *"you can give
  it more autonomy if needed so it doesn't wake you unnecessarily"*): it may itself commit and land
  measurement artifacts, bank ROUTINE ledger entries (launches, pin and pool checks, calibration
  passes, housekeeping), and make small already-justified instrument fixes. It messages the
  orchestrator only for belief-changing readings, blockers and owner-go items, meter-gate failures or
  crashes, and batch completion. So routine artifacts are NOT routed through here, and its silence is
  expected rather than a stall. Its tiebreak: message if the ledger's headline entries would read
  differently.
- Budget changes (stop or extend a fleet, new GPU arms) remain the OWNER's call: state them to the
  Training Run session as "escalated to the owner", never as an instruction. Never ask a peer to do
  something this session's own permissions would block.
- Peers cannot grant owner approval: relay, never escalate. A peer's denied action is never done
  on its behalf.
- **Peer refinement rounds are capped (owner, 2026-09-11).** When the Training Run raises a point on a
  banked entry, it is answered ONCE, in the next entry that bears on it, and not acknowledged in chat;
  when it raises a point that needs a decision before a number exists, one message carries the
  decision. A chain of amendments to amendments is the failure mode; the ledger is append-only, so
  the fix is to batch, not to stop correcting.
- Memory: a durable owner ruling is written to the project memory the moment it is given, and the
  matching section of this file is updated in the same pass.

## 6. Owner availability and the scope of unasked action

- **There is no upper limit on what the orchestrator may commit the GPU to without asking** (owner,
  2026-09-06): "feel empowered to dispatch the next reasonable action, there is no time limit." The
  owner checks in morning, afternoon and evening and can review anything after the fact; review is
  never a blocker. **Decide arm by arm from the data** — read an arm, then choose the next, rather
  than committing to a fixed batch — as long as an answer is ready whenever the GPU frees or the
  Training Run session needs one.
- **The one hard rule: if the orchestrator does not hold a ~1-WEEK goal from the owner, it ASKS.**
  The current goals are stated in `designs/research_state/UNDERSTANDING.md` §1 ("The current
  goals"); when they are exhausted or superseded, ask for the next.
- **A blocked Training Run session never idles the GPU, at any hour.** (Originally a night rule —
  20:00–08:00, where an idle GPU costs ~12 GPU-hours — generalized by the no-cap grant above to any
  hour.) Pick, in order: the REGISTERED successor arm (launched under `TRAINING_RUN_SOP.md` §1's
  checks); a relaunch of the same arm with the minimal fix, same run name and same pin, when the
  block is operational (OOM, crash, stale pin); the next cell already queued in `UNDERSTANDING.md` or
  the ledger tail, on its registered read. Record the decision and its reason in the ledger,
  push-notify once, and hand the run back to the Training Run session — or run its four layers here
  if that session is dead.
- **Decisions put to the owner: notify any time; no reply within 15 minutes ⇒ take the stated
  default** (owner, 2026-09-06 — *"if I don't respond within 15m, take an action if reasonable"*).
  The notification carries (a) the decision, (b) the default that will be taken, (c) "acting at HH:MM
  unless you say otherwise". Schedule the 15-minute wake, then act on the default and log it in the
  ledger. This is the one relaxation of "never push routine progress": a DECISION request may be
  pushed whenever it arises.
  **How to pick the default (owner, 2026-09-24):** the option MOST RELATED TO THE GOAL. A GIGO fix
  is taken (fix it); the next build step in the owner's queue is taken (grind it); a TASTE or design
  CALL, one with no goal-derived answer (e.g. whether to delete a measured-neutral path now or
  later), is DEFERRED and left for the owner. **The failure this corrects (2026-09-23/24):** three
  decisions were put to the owner in chat only, with no push, no timer and no default taken, and
  the CPU lane sat idle behind them overnight. In off hours a question that lives only in chat
  is not a decision request. PUSH it, schedule the wake, and act.
  **ANY TIME I AM HARD BLOCKED, day or night (owner, 2026-09-24):** push-notify and schedule the
  15-minute wake, whether the block is a decision, a failed precondition or anything else. Assume
  that at NIGHT the owner will not see the push at all, so the default is what actually happens.
  **If no goal-related path can be picked, fall back to near-zero-quota work that keeps the box
  useful:** run the fuzz tests and fuzz scripts (CPU busy, ~0 quota, and they find real bugs),
  continue the plateaued arm on the GPU, or the next queued cell. An idle CPU or GPU while I wait
  is never the default.
- **Alerting is Remote Control only** (owner, 2026-09-06 — an external channel, ntfy/Slack/email, was
  declined): a fully dead session cannot reach the owner, and that is accepted. Therefore the OS
  watcher's status file is the record of any unattended period and is the FIRST thing a new session
  reads.
- **No review gate on landings** (owner, 2026-09-06): the static gates plus one logical unit per
  commit are sufficient; the owner reads the ledger.
- **Never on the orchestrator's own authority**: a retention apply, a baseline `set`, any deletion,
  a `--sync-to-main` batch, anything the owner reserved by name.

## 7. When an agent stalls, and how to wait — mechanics

**2026-10-07 · THE KEEP-ALIVE LATCH IS THE STALL CAUSE, AND IT IS PATCHED (measured; owner + Debug Oct).**
- **Cause:** in stock Claude Code, ONE connection error ("Stale connection — disabling keep-alive for retry") switches keep-alive OFF for the rest of the process's life, and nothing turns it back on.
- **What follows:** every request opens a fresh connection, with 60 s byte-watchdog stalls and non-streaming fallbacks. The retries are then REJECTED by the server ("previous_message_id has already been continued" / "No thread state"), so each stall also forces a full uncached re-upload.
- **The patch** makes that switch a no-op (8 bytes, reversible).
- **Measured on the orchestrator's own debug log:**
  - before, 07:00–12:37 PT: **131 stalls in ~1,725 requests (7.6 %)** and 101 rejected retries;
  - after, 12:37–16:19: **0 stalls in ~2,190 requests**, including the day's busiest hour (967 requests), with no silent gap ≥ 40 s;
  - the trigger fired twice after the patch, and the process stayed pooled both times.
- **Caveat:** one afternoon; a server-side change is not ruled out.
- **The tool:** `~/.claude/tools/cc_keepalive_patch/cc_keepalive_patch.py` (on PATH as `cc_keepalive_patch.py`):
  - `self`: is the claude process above this shell patched? It reads `/proc/<pid>/exe`;
  - `claude <args>`: the launcher. It patches if needed, then runs claude, and REFUSES (exit 2) if the binary's layout changed after an update;
  - `status | apply | restore`: inspect, patch, or undo.
- **A restart is no longer the only cure; relaunching PATCHED is.** An unpatched session that has latched stays degraded until it is relaunched through the tool. Older text in this section that treats a stall as an unexplained server hang is superseded by this entry for the latch path.

**🚨 NEVER AN UNBOUNDED WAIT ON A SUB-AGENT (owner, 2026-10-07).** A completion notification can fail to arrive (a stall, a crash, a harness restart), and a session whose only wake source is that notification can hang forever. Every session that dispatches agents keeps a bounded wake source armed for as long as any agent it dispatched is live:
- **The orchestrator and any other main session:** the `idle-keepalive` plugin (user-scope, `~/.claude/local-plugins/idle-keepalive`, installed 2026-10-19; it replaced the `:07 / :37` health-check cron) IS the bounded wake: after 55 min with no activity it wakes the session with a role-aware health prompt, and goes dormant only after the session answers exactly "ok" (nothing live). A main session arms no timer of its own; it never answers "ok" while an agent it dispatched is live. The Training session keeps its own 55-min cron while a run is live, with the plugin as a backstop.
- **A sub-agent:** the plugin does not wake sub-agents. A sub-agent waiting on a job or on its own sub-agents keeps ONE bounded watcher. It prefers one on the job itself (below), which wakes it only when the job ends or at 55 min; otherwise `timeout 3300 sleep 3300`. On a wake it makes ONE cheap status read (its worktree's `git log -1` / `git status | wc -l`, or its artifact) and re-arms. **Every turn a sub-agent ends notifies its caller** (2026-10-20: agents that ran overlapping monitors or short polls woke the orchestrator about once a minute with "Waiting."), so it ends a turn only with a result, a blocker or a watcher wake. It never runs two watchers, and lets the last one lapse once its work has reported. This is written into all six agent definitions (`~/.claude/agents/*.md`, 2026-10-07; the no-chatter rule 2026-10-20).
- **Waiting on a specific job:** `timeout 3300 bash -c "while [ -d /proc/<PID> ]; do sleep 30; done"`, never a self-matching `pgrep -f`, and never `kill -0` (inside a sandboxed agent shell it can read a live PID as dead: the D3 look-1 reader, 2026-10-26). That `timeout` bounds the WATCH only: **never wrap the queued job itself (`mem_cap.sh …`, `ship_gate.sh run`) in `timeout`**; its run-time bound is `--max-run-s` (§2).
- **Why 3300 s:** it is under the 1 h prompt-cache TTL, so a timer wake costs one cheap cached turn instead of a full context re-pay.

**The rule behind all of it: the stream-idle timeout must be comfortably LESS than the stall
watchdog.** The two watchdogs are layered — the byte-stream one ERRORS-and-RETRIES (recoverable,
honours `CLAUDE_CODE_MAX_RETRIES`), the stall one ABORTS the agent (fatal, and its message literally
reads *"stream watchdog did not recover"*). Invert the ordering and every recoverable stall becomes a
dead agent; that inversion killed agents 3-for-3 and 5-for-5 in August 2026.

| | stream idle (recovers) | stall watchdog (kills) | outcome |
|---|---|---|---|
| `Agent` tool, old | 1800 s | 600 s default | kill first → **DEAD** |
| `Workflow`, old | 1800 s | 180 s hardcoded | kill first → **DEAD** |
| `Agent` tool, now | **180 s** | 600 s (env-tunable) | recover first → survives |
| `Workflow`, now | **180 s** | 180 s default | a TIE → still pass `stallMs` |

- **`Workflow`: pass `stallMs: 900_000` on EVERY `agent()` call.** Workflow subagents have their own
  watchdog **hardcoded** in the binary (`K2b=180000, B1p=5` — 3 minutes, 5 retries, verified by
  string-inspecting v2.1.226); there is no env var and no `settings.json` key, only the per-call
  override (`ye = _e?.stallMs != null ? Number(_e.stallMs) : K2b`). `stallMs` appears in no tool input
  schema, so it is Workflow-only — the `Agent` tool rejects it. Measured: two workflows with no
  `stallMs` returned **0 results of 5 and 0 of 4**; the same script with `stallMs: 900_000` returned
  **8 of 9**. `600_000` now suffices (~3× headroom over the 3-minute stream recovery) but `900_000`
  stays the default. **Invariant: `stallMs` > the stream-idle timeout, always.**
- **`CLAUDE_ASYNC_AGENT_STALL_TIMEOUT_MS` covers the `Agent` tool only** (`env || 600000`; set to
  1800000 on this box) — which is why a `180000` in a Workflow error looks impossible until you know
  there are two watchdogs.
- **Never "fix" a stall by raising a timeout.** Raising it only lengthens the hang and, past the
  stream timeout, guarantees the kill lands first. The 2026-08-11 binary trace found that setting
  `CLAUDE_STREAM_IDLE_TIMEOUT_MS` skips the sensible-default branch entirely and pins the idle
  deadline at the caller's value, so `1800000` sat at the 30-minute clamp and a silently-stalled
  stream was waited on for a full 30 minutes. The UI's "will retry in 26m · check your network" is
  that deadline counting down, not backoff — which is why a manual nudge always recovered instantly.
- **A stalled `Agent` is RESUMED, not redone**: `SendMessage` to its agentId resumes it from its
  transcript. **The stop rule: if two consecutive resumes produce nothing ON DISK, stop resuming and
  do the work inline.** Measured — a build agent died at its first tool call four times (spawn plus
  three resumes), ~30 minutes, `git status` at 0 changed files throughout; inline then completed the
  whole build in about the wall time the dead attempts had burned. Resume is only worth it when there
  is state to resume TO. Mitigation that helps marginally: instruct the agent to write a scratchpad
  checkpoint file as its FIRST action.
- ⚠️ **A queued `SendMessage` can REVIVE an agent the owner already killed** (2026-08-14): resume
  messages sent while an agent is stalled queue and fire later — one revived a doc-editing agent after
  it had been stopped and the work taken over and pushed. After a kill or an inline takeover, send one
  final "STOP — task complete, make no edits" to drain the queue.
- **Run `ListAgents` FIRST when diagnosing stalls** — on 2026-08-10 it showed ~148 peer sessions on
  the account; contention is account-wide and invisible from one session. The diagnostic signature of
  a stall is a transcript ending on a **`user`-role tool result with no assistant turn after**: the
  tool returned, the next model stream produced nothing. Long quiet tools are innocent, and "emit
  periodic output" instructions do not help.
- **Never report agent ERRORS as "no findings".** `parallel()` returns `null` for a failed agent, so
  `findings.length === 0` is ambiguous; track failures and return a distinct status (`REVIEW DID NOT
  RUN` / `PARTIAL`). One script reported a total failure as a clean bill of health. Diagnose from
  `journal.jsonl` in the transcript dir — the field is **`result`**, not `value`; many `started` lines
  with zero `result` lines is the signature. Cost of learning this: 5.6M subagent tokens across three
  attempts.
- Datapoint 2026-09-01 (Claude Code 2.1.258): one Opus `Agent` in an isolated worktree, 29 tool uses,
  4.7 min, 123k tokens, no stall and no retry, while a training fleet and a CPU probe ran. n=1 at
  concurrency 1 — it says the single-agent path is healthy on this version, nothing more.

**Waiting on a long background command** — how you wait is a real cost; on 2026-08-09/10 it dominated
a session's wall clock more than the compute did.

- **Never wait on a `pgrep` pattern that appears in the waiter's own argv.** `until ! pgrep -f
  "pytest src/"` matches the shell running that very loop and can never exit — hit three times in one
  session, once needing a `pkill` that matched itself too. Wait on a **PID** (`until [ ! -d /proc/<pid> ]`)
  or on **file content**. 🚨 Inside a `Monitor` this trap fails SILENTLY: a drain watcher gated on
  `pgrep -f "chrome-linux64/chrome --headless" | wc -l` counted itself, so the all-clear was
  unreachable and the monitor ran forever emitting progress lines — indistinguishable from "not done
  yet" (2026-09-06). In a Monitor prefer signals that cannot self-match (`ps -p <pid>`, `pgrep -P
  <parent>`, file mtimes, log content); if `-f` is unavoidable use the bracket trick (`[c]hrome`); and
  before arming, ask *does my own command line contain the string I am grepping for?* Also never
  `pgrep -c … || echo 0` — `pgrep -c` prints "0" AND exits 1, so the idiom yields "0\n0" and every
  integer test on it silently fails.
- **`cmd | tail -N` writes NOTHING until the command exits.** Redirect to a plain file (`> /tmp/x.log
  2>&1`, optionally `nohup … &`) so partial progress is readable, then tail it.
- **Do not poll.** Each read of an empty file is a wasted turn, and turns are the expensive unit.
  The pattern that works fires once, on real completion, with the summary line:
  ```
  Monitor({command: 'until grep -qE "passed|failed|error" /tmp/suite.log 2>/dev/null; do sleep 15; done;
                     grep -E "passed|failed|error" /tmp/suite.log | tail -2',
           description: 'unit suite completion', timeout_ms: 2400000})
  ```
  The filter must match FAILURE words too — a monitor that greps only the happy path stays silent
  through a crash, and silence is indistinguishable from "still running". `run_in_background: true`
  on the job itself gives one completion notification for free; prefer it when "it's done" is all
  that is needed.
- **The PID right after `nohup … &` is often NOT the real child.** A launch line spawns a wrapper bash
  plus the python child; a `pgrep … | head -1` once returned a transient pid that died seconds later
  and the watcher reported DIED while the run was healthy — a manufactured false failure, worse than
  no watcher. Re-verify (`pgrep -af train_rl_agent | grep "bin/python3"`) before arming, and prefer
  watching the LOG for a success/failure token over watching a pid.

### 7.w — The agent-health layers (standing practice, 2026-09-30)

On 2026-09-29/30 agent-owned background waits failed SILENTLY for up to 4 h each — seven
`while pgrep -f PAT` loops matching their own `bash -c` wrapper, and a `flock gpu.lock` around a
command that takes the same lock itself (15 min at 0% CPU on its own ancestor's lock). Only the
hourly LLM check caught them. Three layers now stand, cheapest first:

1. **Prevention — the self-match hook** (`~/.claude/hooks/self_match_guard.py`, user-level
   PreToolUse on Bash): refuses `pgrep -f` / `pgrep --full` with an unbracketed pattern, any
   `pkill -f`, and an unbracketed `ps … | grep` inside a `while`/`until`. It lets through `while [ -d /proc/<pid> ]`,
   `[x]`-bracketed patterns and `while kill -0 <pid>`. **What the hook lets through is not what a session may write: never
   `kill -0`** (the "Waiting on a specific job" rule above: in a sandboxed agent shell it reads a live PID as dead); the hook is the
   owner's config, outside the repo, and its own text still suggests it (`TECH_DEBT_BACKLOG.md`). Escape hatch: a `# self-match-ok` comment saying why. Since 2026-10-20 it also refuses any SIGNAL SENT TO PIDs FOUND BY A NAME MATCH (`pkill`, `killall`, `kill $(pgrep …)`, `pgrep … | xargs kill`, a captured PID list killed later; `pgrep -P <pid>`, explicit PIDs and `kill -- -<pgid>` stay allowed; tests: `~/.claude/hooks/self_match_guard_test.py`). The GPU
   half of the class is fixed in code: every lock taker goes through `utils.gpu_lock` /
   `scripts/ops/gpu_lock.sh`, which is re-entrant for children and raises `GpuLockSelfDeadlock`
   on an ancestor holder. The MEMORY half (2026-09-30: three global OOM kills of a 74-82 GB python3,
   each tearing down the whole tmux scope — claude, every agent, every `setsid` job — because the
   scope had `OOMPolicy=stop`): **any exploratory or one-off heavy job (traces, benchmarks,
   measurement drivers, anything that loads many checkpoints) runs under
   `scripts/ops/mem_cap.sh <GB> <cmd>`** — its own scope with a hard cap, inside the shared
   `gen3ai-heavy.slice` (aggregate cap 64 GB by default), at `oom_score_adj` +500; an overrun kills
   only that job (exit 86). Say so in every brief that runs one, with §2's three rules for a queued job. The owner set the user manager's
   `DefaultOOMPolicy=continue` the same day (`~/.config/systemd/user.conf.d/oom.conf`), so a scope
   now survives an OOM kill of one child — but a global OOM still kills whatever the kernel picks.
2. **RETIRED as a cron (owner, 2026-10-04: *"more of a problem than a helper"*) — do NOT schedule it.** The script
   stays as an on-demand diagnostic; what it checks, when run by hand: `python3 /home/goodlad/dev/gen3ai/scripts/ops/idle_waiter_watchdog.py`
   (formerly on this session's `*/15` cron). Silent + exit 0 when all is well; one line per flag (pid, age,
   Claude session pid + cwd, command, reason) + exit 1 otherwise. It flags a lock SELF-DEADLOCK on
   the first run and an IDLE-WAITER (a >10-min poll loop / flock / lock wait under a Claude session
   whose subtree CPU and wait targets have not moved since the last run), and a DUPLICATE-WAITER
   on the first run (two or more identical waiters, older than 2 min, in one Claude session — a
   Bash-tool timeout backgrounds a wait instead of ending it, so every retry adds a loop; Lane K
   held five on 2026-09-30, none idle), and a BIG-RSS — an UNCAPPED process of this user (session descendant or DETACHED job) at ≥ 24 GB
   RSS (every run), or grown ≥ 8 GB since the last run AND above half the box's RAM. A CAPPED one
   (any `memory.max` below `max` in its cgroup chain) or growth alone is BIG-RSS-INFO, shown only by
   `idle_waiter_watchdog.py --status`, never paged. A detector only — it never kills. A flagged line is a prompt for step 2 of the hourly check below, not a verdict.
3. **The hourly agent health check at :07** — a cron whose prompt asks every live dispatched agent
   (SendMessage) for four points: **(1) PIDs** — every background process or waiter it owns, with
   elapsed time and command; **(2) waiter safety** — each waiter uses `[ -d /proc/<pid> ]` or a
   `[x]`-bracketed pattern and cannot match its own argv; kill (by explicit PID) any that is idle-
   looping on a finished target; **(3) progress** — the log advanced since the last check, and
   idle CPU means a deadlock, so `py-spy dump` it; **(4) a one-line status + revised ETA**.
   **Every finding gets a CLASS fix** (a hook, a helper, a gate), not just the instance killed.
   **The disk line (2026-10-09):** the check also reads `df -h /` (the run archive's filesystem) and treats
   free space below 2 x ONE run's need as a FINDING (one 15M-step run fills ~4.2 GB on disk; `utils.disk_guard`'s
   REQUIRED for it is ~9.7 GiB with margin and reserve — `python -m main.launcher --dry-run …` prints the
   arithmetic). The 2026-10-09 ~07:00 near-miss had the root at 100 % (2.2 GB free) under a screen chain's checkpoint
   writes; the launcher and trainer now refuse a launch that does not fit and stop a run cleanly (`FATAL_DISK`, 8)
   before a write fails, but the cure for a filling disk is still a human freeing `models/`.

**Crons are session-only**: a `CronCreate` job dies with the session and expires after 7 days.
After any orchestrator restart or handoff, RE-CREATE the :07 hourly check — nothing else will
notice it is gone. (The */15 watchdog cron is retired, layer 2.)

### 7.x — 2026-09-09 · THE STALLS ARE FIRST-BYTE HANGS, AND THE 09-06 FIX NEVER COVERED THAT PATH (measured)

~35 subagent deaths in 36 h, every one "Agent stalled: no progress for 600s (stream watchdog did not recover)", every one AT A MODEL REQUEST (after a prompt or a tool result), never inside a tool. Over 5,174 subagent turns + 373 parent turns from the transcripts: a hard spike at **300–320 s** (171 turns); of turns with ≥600 output tokens, **95 of 175 took ≥295 s**; the parent (Fable) shows the same wall on 10 % of its turns — not model-specific. Stall rate per request ~4–6 % flat across idle gaps, **14 % after a >600 s idle** (stale keep-alive contributes a minority).

**Three timers in the 2.1.263 binary, and only one was disabled:** `CLAUDE_ENABLE_BYTE_WATCHDOG=0` (the 09-06 fix) turns off the mid-stream BYTE watchdog only. The **first-byte window** is separate (`StreamNoResponse`): 300 s by default (`max(CLAUDE_STREAM_IDLE_TIMEOUT_MS, 300000)` floor), on fire a SILENT retry once with a window up to 599 s — so a hung first attempt costs exactly ~300 s and the retry succeeds in 10–20 s (the 310–320 s quantization). The **agent stall watchdog** is 600 s unless `CLAUDE_ASYNC_AGENT_STALL_TIMEOUT_MS` is set — a hung retry kills the agent. `CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS` is honoured directly (clamped 10 s … 30 min).

**Applied 2026-09-09 in `~/.claude/settings.json` env:** `CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=60000` and `CLAUDE_ASYNC_AGENT_STALL_TIMEOUT_MS=1800000`. Takes effect in NEW sessions only — restart the orchestrator and Training Run sessions to inherit it. Verify by re-running the transcript latency histogram: the 300–320 s spike should move to ~60–80 s and the deaths should stop.

**Corrections to this section's earlier advice:** "background long tool calls because silent foreground calls trip the watchdog" was the wrong mechanism — stalls are at API requests, not tools. Backgrounding stays good hygiene (it keeps the agent responsive to a resume) but is not a stall fix. **RESUME still works and is still the first move** (every resumed agent continued from where it stopped); with the 30-min agent timeout it should rarely be needed.

## 8. Long-running jobs the orchestrator launches itself

- Any long job launched from HERE gets the four layers of `TRAINING_RUN_SOP.md` §2 — OS watcher, OS
  chain when multi-stage, `Monitor` on the status file filtered to terminal and failure lines, and a
  **55-minute** fallback cron whose prompt carries the REPAIR steps, the invalidating conditions and
  the notification policy. Layers 1–2 are OS processes and survive a dead session; layers 3–4 are
  session-scoped and are the only ones that reach the owner. Say that asymmetry out loud on any
  handoff.
- **No watchers on the Training Run's arms** (owner, 2026-09-02 — *"you don't need to monitor the
  training run — the training run has fallback crons set and will message you"*). Monitors and
  background polls here are for THIS session's own dispatches (CPU probes, agents) only; a second set
  of arm-transition watchers is duplicate noise and duplicate chat events. This narrows the four-layer
  rule to this session's jobs; it does not relax it in `TRAINING_RUN_SOP.md`.
- **The core split is this session's decision, and so is the pin enforcer** ([`core_split.md`](core_split.md)).
  Which CPUs the trainer and the agents get lives in `utils.core_split` (`python -m utils.core_split show`). The
  orchestrator gave the go for the one-time A/B (it ran 2026-11-10: `5+3` kept) and gives it for any re-measure,
  has the training session queue the split its RESULT line names (`set <split> --next-launch`), and orders a
  rollback (agents first, §7 there). The
  pin enforcer (this session's script: while a GPU lease is held it re-pins every nice-19 process to the agent
  list every 30 s) reads `python -m utils.core_split agent-cpus` once per cycle and skips the cycle when the read
  fails; a literal list in it silently undoes an adopted split for every agent job.
- Retire a cron when its work lands. It is session-only and auto-expires in seven days, but a wake on
  finished work is noise: offer to remove it, then remove it on the word.
- **Retire a monitor the moment its job's terminal line has fired, and never arm one whose filter can
  match a progress line** (owner, 2026-09-11 — see §5 Cadence). A monitor on a multi-stage script
  watches ONLY the script's own final `DONE` and `exit=[1-9]|Traceback`; stages are not events. Four
  such monitors were retired at once on 2026-09-11 after the owner named the churn.
