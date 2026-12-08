"""X75's VOID-guard reader (``main.x75.guards``): the parameter set against the REGISTERED text (PREREG §2.1, §3,
§4.1, §11, §16.6, §16.9, §16.11), a clean leg 1 and a clean leg 2 (each with one interval restart, in the launcher's
real line order), every guard going VOID on its own, the ``starts`` guard at each kind of start (each allowed and
each forbidden file, the rows, the OFFSET, §16.6 item 2), the stand-in, and the CLI's exit codes.

Synthetic run dirs under ``tmp_path`` only: nothing here touches ``models/`` or the chain's job dir. The shapes are
the REAL ones, trimmed: the records of ``rb_x73_ctl_s7361`` (an unchanged fork of the same parent at the same pin),
its chain files (``7361.launcher.log`` / ``7361.dryrun.txt``), Segment B's restart legs for the interval restart and
``rb_x35_d1wide_s3501``'s launcher log for the crash restart. The K9(b) judge is the X35 kit's real reader on real
TensorBoard event files.

**The child log is written BEFORE the starts file**, as on the box: a fault in what the child printed is a
``make_leg`` argument (``loaded`` / ``ent`` / ``child_extra`` / ``learner``), so every OFFSET is the byte position
the chain would have read from the file as it stands. Only the launcher log, the dry run, the starts file and the
run's records are edited afterwards (``mutate``)."""
from __future__ import annotations

import dataclasses
import json
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pytest

from main.x73 import forks as X73
from main.x73.forks_test import write_tb
from main.x75 import guards as G
from utils.hashing import sha256_file
from utils.paths import repo_path

#: §2.1's table as the module ships it (the ``world`` fixture replaces it: a synthetic file cannot hash to it)
REGISTERED = dict(G.PARENTS)
K9B_TAGS = ("behaviour/max_abs_dlogp_judged", "behaviour/p99_abs_dlogp_current")
ENT_TAG, FPS_TAG = "train/entropy_loss", "time/fps"
GAP = 100_000                       # steps between two TensorBoard points
OWN = "events.out.tfevents.1796308335.host.4101.0"
INHERITED = "events.out.tfevents.0000000000.inherited.0.0"
OTHER_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
#: the child pids of a launch: (the launch's own, the one after its restart)
PIDS = {1: (4101, 4102), 2: (5201, 5202)}
EPOCH = "1796308009"
MATCHUP_SPEC = {"trainee_teams": {"kind": "default_biased", "pin_file": None, "bias_prob": 0.1, "pin_sha": None},
                "opponent_teams": {"kind": "pool", "pin_file": None, "bias_prob": 0.0, "pin_sha": None},
                "mix_kind": "self_play"}
SNAPSHOTS = [f"snapshot_{180_000_098 + 6_000_000 * i:012d}.zip" for i in range(20)]
DOSE_BLOCK = {"lr_now": 1.0e-4, "lr_flag": 3.0e-4, "fork_lr": None, "lr_frozen": False, "batch_size": 2048,
              "grad_accum_steps": 32, "effective_batch": 65_536, "n_epochs": 10, "rollout_rows": 98_304}
#: a leg ends this many steps past its target (the trainer stops at a rollout boundary)
PAST = 24_000


@dataclass
class World:
    models: Path
    archive: Path                   # the archive parents' root
    job: Path
    table: Dict[str, Tuple[int, str, int]]


@pytest.fixture()
def world(tmp_path, monkeypatch) -> World:
    """Three stand-in parents (a run-dir final and its archive copy, byte-equal) as X75's parameter set."""
    models = tmp_path / "models"
    archive = tmp_path / "archive" / "x75_b1_dose" / "parents"
    table: Dict[str, Tuple[int, str, int]] = {}
    for i, (run, (_step, _sha, seed)) in enumerate(REGISTERED.items()):
        for root in (models, archive):
            (root / run).mkdir(parents=True)
            (root / run / "final_model.zip").write_bytes(f"parent final {run}".encode())
            (root / run / "metadata.json").write_text(json.dumps({"num_timesteps": 300_029_001 + i,
                                                                  "dose": dict(DOSE_BLOCK, lr_now=1.25e-4)}))
        table[run] = (300_029_001 + i, sha256_file(models / run / "final_model.zip"), seed)
    monkeypatch.setattr(G, "PARENTS", table)
    return World(models, archive, tmp_path / "job", table)


@dataclass
class Leg:
    """One synthetic launch as it ENDED: the run dir and the chain's three records of it."""
    spec: G.Spec
    log: Path                       # the launcher's own log of this launch
    dry: Path                       # the dry run's transcript taken before it
    starts: Path                    # the chain's starts file

    @property
    def run(self) -> Path:
        return self.spec.run_dir

    def judge(self, rc: int = 0, **kw: Any) -> Dict[str, Any]:
        return G.judge(self.spec, self.log, rc, self.dry, self.starts, **kw)


Mutate = Callable[[Leg], Any]


# ------------------------------------------------------------------------------------------ the synthetic launch
_TB_BYTES: Dict[Tuple[Any, ...], bytes] = {}


def own_rows(start: int, last: int, gap: int = GAP) -> List[Tuple[int, float, Dict[str, float]]]:
    """A fork's own rows: a point every ``gap`` from ``start`` to ``last``, the last step logged TWICE (the final
    dump)."""
    steps = list(range(start + gap, last, gap)) + [last, last]
    return [(s, 1.8e9 + i, {K9B_TAGS[0]: 1e-4, K9B_TAGS[1]: 2e-5, ENT_TAG: -0.5, FPS_TAG: 1300.0})
            for i, s in enumerate(steps)]


def write_own_tb(run: Path, rows: Sequence[Tuple[int, float, Dict[str, float]]], key: Optional[Tuple[Any, ...]]) -> None:
    """The fork's own event file (``key``: reuse the bytes of an identical earlier write)."""
    path = run / "tb" / OWN
    if key is not None and key in _TB_BYTES:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_TB_BYTES[key])
        return
    write_tb(run, OWN, rows)
    if key is not None:
        _TB_BYTES[key] = path.read_bytes()


def child_block(run: Path, pid: int, loaded: Any, *, learner: Optional[Tuple[int, int]],
                ent: Optional[str] = "0.0125", ends: str = "complete", extra: Sequence[str] = ()) -> str:
    """One process of the child in ``launcher_child.full.log``, in the trainer's own order (trimmed). ``loaded``:
    the path of its ``Loading existing model from`` line (None: no line; a list: one line each). ``learner``:
    (seed, step) of its ``[LearnerSeed]`` line (None: no line). ``ent``: the table's value (None: no row; a string
    holding ``|``: that whole line)."""
    lines = ["", f"===== child attached 2026-12-08 06:26:49 (pid {pid}) =====",
             "[Belief] resume: inheriting saved --opp-belief-aux-coef 0.05 (pass it explicitly to override).",
             f"[DiskGuard] disk space  : ✓ 42.39 GiB free on {run} vs 15.68 GiB REQUIRED"]
    paths = [] if loaded is None else list(loaded) if isinstance(loaded, (list, tuple)) else [loaded]
    lines += [f"Loading existing model from {p}" for p in paths]
    if learner is not None:
        lines.append(f"[LearnerSeed] --seed {learner[0]}: the learner's global streams seeded 1611347633 for the "
                     f"segment at step {learner[1]:,} (gen3_learner_segment_seed_v1)")
    lines += ["Continuing Training (Steps: 49,970,283 remaining of 350,000,000, LR: 1.00e-04 (saved=1.00e-04))",
              f"Logging to {run}/tb", *extra, "----------------------------", "| hparams/      |          |"]
    if ent is not None:
        lines.append(ent if "|" in ent else f"|    ent_coef   | {ent:<9}|")
    lines += ["|    gae_lambda | 0.8      |", "----------------------------",
              "|    start_realized_mean_pool       | 0.54       |"]
    lines.append({"complete": f"Training complete. Model saved to {run}/final_model",
                  "interval": f"[ABORT] Checkpoint saved → {run}/{G.INTERRUPTED}",
                  "crash": "Traceback (most recent call last): RuntimeError: the card"}[ends])
    return "\n".join(lines) + "\n"


def launcher_lines(run: Path, starts: Sequence[Tuple[int, Sequence[str]]], *, last: int, interval: float = 6.0,
                   role: str = "fork") -> str:
    """The launcher's own log of one launch: ``starts`` = [(child pid, the lines of that process)], with the
    restart lines BETWEEN two starts at the end of the earlier one's lines (the real interleaved order)."""
    out = ["🖥  No TTY on stdin — launcher running HEADLESS (TUI disabled, events echoed below).",
           "[06:26:43] gpu health   : ✓ gpu_health: OK — nvidia-smi: clean | kernel: clean",
           "[06:26:45] ♻️  recipe: 41 untyped knob(s) restored from the record and passed TYPED: n_envs=256  "
           "n_epochs=10  ent_coef=0.0125  self_play=True",
           "[06:26:47]       ent_coef                 0.0125     (TYPED)   production: 0.05",
           f"[06:26:49] 🚀 Starting — restart every {interval}h",
           "[06:26:49] 🐍 Interpreter: python3 (torch 2.8.0+cu126) — carries the run's recorded torch",
           f"[06:26:49] 📌 --pin-commit {G.PIN} → {G.PIN}"]
    for i, (pid, lines) in enumerate(starts):
        out += [f"[06:26:49] ✅ Child PID {pid} started",
                f"[06:26:50] [Recipe] --model launch ({role if i == 0 else 'restart'}): vf_coef=0.5 from "
                f"model_config.json",
                "[06:27:01] 🧭 [MATCHUP fb823b7177] trainee teams: full pool + 10% sample-team bias",
                *lines]
    out += ["[10:49:08] ✅ Training complete — all steps done", "",
            f"📄 Full child log: {run}/launcher_child.log",
            f"📚 Untrimmed copy (rotating, 1 file(s)): {run}/launcher_child.full.log", "",
            "── Training session ended ──────────────────────────────────────", f"  Run folder : {run}",
            f"  Restarts   : {len(starts) - 1}", f"  Last step  : {last:,}", "  Last reward: 0.56",
            "  FPS        : 1,305", f"  Last model : {run}/final_model.zip"]
    return "\n".join(out) + "\n"


SEEDED = ("[06:27:03] 🌱 [SELFPLAY] [pool] seeded 20 snapshots + metadata from {parent} (win_rate_vs_bots=93.75%) "
          "[files: summary.json, win_rate_vs_bots.txt, model_config.json] [step filter <= {step}: none later]")
POOL = "[06:27:03] 🎮 [SELFPLAY] Pool has 20 snapshots, win_rate_vs_bots=93.75% → self_play_fraction=90%"
RESUMING = "[06:27:16] ▶️ Resuming at LR 1.00e-04, epochs 10 (checkpoint LR=1.00e-04)"
EVAL = "[06:56:13] 🧪 Self-play eval @ 302,000,092: bots 92.5%, pool 57.4%"
MAGNET = "[15:55:02] 🧲 [MAGNET] --magnet-kl-coef 0.05: loss += 0.05 · KL(pi || magnet)"
VERSION_FATAL = "[ModelVersion] FATAL: config 170 vs 161"


def interval_restart(named: str = G.INTERRUPTED, minutes: float = 360.0) -> List[str]:
    """Segment B's lines, in their order (``rb_b1c_s5101_to300M.launcher.log`` lines 155-158)."""
    return ["[13:54:43] ⏳ 6.0h elapsed — waiting for child to reach rollout boundary…",
            f"[13:59:41] ♻️  Restart interval ({minutes:.1f}m) elapsed — restarting at rollout boundary",
            f"[13:59:42] ✅ Restarting from {named}",
            "[13:59:42] ℹ️  main diverged to c23e2c93f — pinned worktree unaffected"]


def crash_restart(named: str) -> List[str]:
    """A real crash restart's lines at the pin, in their order (``rb_x35_d1wide_s3501``'s launcher log of
    2026-10-22; ``src/main/launcher/run.py`` lines 855-857 at ``15136b61``)."""
    return ["[17:17:01] 🛑 Child crashed (exit 1) — saved crashes/restart_err_20261022_171701_07fcf0.txt · crash #1",
            f"[17:17:01] ♻️  Auto-restart #1 after crash from {named}",
            "[17:17:01] ℹ️  main diverged to f60c7e5f5 — pinned worktree unaffected"]


def restarting_restart(named: str) -> List[str]:
    """The form PREREG §16.6 item 1 names for a crash restart: ``Restarting from <file>`` with NO interval line."""
    return ["[17:17:01] 🛑 Child crashed (exit 1) — saved crashes/restart_err_20261022_171701_07fcf0.txt · crash #1",
            f"[17:17:01] ✅ Restarting from {named}"]


def dry_run_text(spec: G.Spec, began: int) -> str:
    """The launcher's ``--dry-run`` transcript of ``spec``'s launch (its real lines, trimmed)."""
    of = spec.parent_dir if spec.form == G.FORK else spec.run_dir
    tail = "[would be created]" if spec.form == G.FORK else "[EXISTS — a real launch WRITES INTO IT]"
    return "\n".join([
        "── launcher --dry-run — resolving only, nothing will be created ────────────",
        f"  role        : {spec.form} of {of}",
        "  recipe      : 41 untyped recipe knob(s) / run flag(s) restored from the PARENT's record and passed to "
        "the child TYPED:", "                n_envs=256  n_epochs=10  ent_coef=0.0125  self_play=True",
        f"  run dir     : {spec.run_dir}   {tail}", f"  --model     : {spec.model}",
        "  on restart  : RESUME role — --model → the run's latest checkpoint",
        f"  pin         : {G.PIN}  (source: pin_commit)",
        f"  steps       : --steps {spec.target:,} vs checkpoint at {began:,} (sidecar) → "
        f"+{spec.target - began:,} steps",
        "  run torch   : 2.8.0+cu126  (recorded in metadata.json)",
        f"  restarts    : every {float(spec.interval_hours)}h, grace 20.0 min, max 3 crash restart(s), nice 10",
        "  ✓ DRY RUN — this command would launch. Nothing was created or modified."]) + "\n"


def write_record(spec: G.Spec, *, step: int, **edit: Any) -> None:
    """``metadata.json`` and ``model_config.json`` as the trainer leaves them at the end of ``spec``'s launch
    (``rb_x73_ctl_s7361``'s fields, trimmed). ``edit`` overrides one field each (see the body); a value of
    ``DROP`` leaves the key out."""
    d, fork_step = spec.run_dir, edit.get("fork_step", spec.parent_step)
    script = "/repo/src/main/launcher/__main__.py"
    restart = spec.form == G.RESTART
    md = {"saved_at": "2026-12-08T18:49:03.633645+00:00", "git_hash": G.PIN,
          "torch_version": edit.get("torch", G.TORCH), "pin_source": "pin_commit",
          "pin_history": [{"git_hash": p, "pin_source": "pin_commit", "first_step": fork_step, "last_step": step,
                           "torch": edit.get("pin_torch", G.TORCH)} for p in edit.get("pins", [G.PIN])],
          "ent_coef": edit.get("ent_coef", 0.0125), "magnet_kl_coef": edit.get("md_kl", 0.0),
          "magnet_refresh_steps": 2_000_000, "init_num_threads": 1, "num_timesteps": step,
          "cli_args": {"model": str(d / G.INTERRUPTED), "run_dir": str(d),
                       "run_name": None if restart else spec.run, "steps": spec.target,
                       "seed": edit.get("cli_seed", spec.seed), "ent_coef": edit.get("cli_ent", 0.0125),
                       "magnet_kl_coef": edit.get("cli_kl", 0.0), "n_epochs": 10},
          "launcher_command": " ".join([script, *G.registered_argv(spec)]),
          "original_command": " ".join([script, *G.registered_argv(spec, first=True)]),
          "dose": edit.get("dose", DOSE_BLOCK),
          "lineage": {"schema": 1, "role": edit.get("role", "fork"), "fork_step": fork_step,
                      "fork_parent": {"path": str(spec.parent_dir / "final_model.zip"),
                                      "run_dir": str(edit.get("lineage_dir", spec.parent_dir)),
                                      "run_name": edit.get("parent_run", spec.parent_run), "git_hash": G.PIN,
                                      "num_timesteps": edit.get("parent_steps", fork_step),
                                      "sha256": edit.get("parent_sha", spec.parent_sha256)}},
          "matchup_history": edit.get("matchups", [{"hash": G.MATCHUP_HASH, "spec": MATCHUP_SPEC,
                                                    "recorded_at": "2026-12-08T14:31:57.212591+00:00"}])}
    for key, name in (("matchup_history", "matchups"), ("dose", "dose"), ("magnet_kl_coef", "md_kl")):
        if edit.get(name) is DROP:
            del md[key]
    if edit.get("cli_kl") is DROP:
        del md["cli_args"]["magnet_kl_coef"]            # type: ignore[attr-defined]
    cfg = {"arch_signature": "gen3_mon_tied_gain_v1", "arch_source": None, "config_version": 170,
           "magnet_kl_coef": edit.get("kl", 0.0), "magnet_refresh_steps": 2_000_000}
    if edit.get("kl") is DROP:
        del cfg["magnet_kl_coef"]
    (d / "metadata.json").write_text(json.dumps(md))
    (d / "model_config.json").write_text(json.dumps(cfg))


DROP: Any = object()


def periodic(spec: G.Spec) -> str:
    """The periodic checkpoint a crash restart of ``spec``'s launch resumes from."""
    return f"checkpoint_{spec.target - 1_000_000 + 150}_steps.zip"


def began_at(spec: G.Spec) -> int:
    """The step ``spec``'s launch starts from: the parent's (a fork), leg 1's end (leg 2)."""
    return spec.parent_step if spec.form == G.FORK else G.TARGETS[1] + PAST


def make_leg(world: World, spec: G.Spec, *, restart: Optional[str] = "interval", named: Optional[str] = None,
             between: Optional[Sequence[str]] = None, loaded: Optional[Mapping[int, Any]] = None,
             ent: Optional[Mapping[int, Optional[str]]] = None,
             child_extra: Optional[Mapping[int, Sequence[str]]] = None, learner: Any = True, gap: int = GAP,
             last: Optional[int] = None, **edit: Any) -> Leg:
    """The run dir as it stands when ``spec``'s launch has ENDED, and the chain's records of that launch. Leg 2 is
    built on a clean leg 1 (the child log is appended, the records persist).

    ``restart``: the one restart inside the launch: ``interval`` | ``crash`` (the pin's ``Auto-restart #n after
    crash from`` line) | ``restarting`` (``Restarting from`` with no interval line) | None. ``named``: the file the
    launcher's restart line names (default: the interrupted save after an interval, else the newest-but-one
    periodic checkpoint). ``between``: the launcher's lines between the two starts, replacing the default.
    ``loaded`` / ``ent`` / ``child_extra``: {start number: what that start's child block loads / its ``ent_coef``
    value / extra lines}; ``learner``: False = no ``[LearnerSeed]`` line, a (seed, step) = start 1's.
    In a path, ``<run>`` / ``<models>`` / ``<archive>`` are the run dir, the run archive, the archive parents'
    root."""
    d = spec.run_dir
    end = spec.target + PAST
    began = began_at(spec)

    def path_of(v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return [path_of(x) for x in v]
        return v if v is None else (str(v).replace("<run>", str(d)).replace("<models>", str(world.models))
                                    .replace("<archive>", str(world.archive)))

    if spec.leg == 2 and not spec.standin:
        make_leg(world, G.leg_spec(spec.run, 1, models_dir=world.models, archive_parents=world.archive))
        (d / "tb" / OWN).unlink()
    else:
        shutil.rmtree(d, ignore_errors=True)            # a fresh run dir: no earlier fault stays
        (d / "checkpoints").mkdir(parents=True)
        (d / "snapshots").mkdir()
        (d / "snapshots" / "pool_seed.json").write_text(json.dumps({
            "schema": 2, "parent_run_dir": str(spec.parent_dir), "parent_run_name": spec.parent_run,
            "parent_pool_dir": str(spec.parent_dir / "snapshots"), "fork_step": spec.parent_step, "n_snapshots": 20,
            "snapshots": SNAPSHOTS, "dropped_steps": [], "pruned_summary_keys": [],
            "files": ["summary.json", "win_rate_vs_bots.txt", "model_config.json"]}))
        write_tb(d, INHERITED, [(spec.parent_step - (4 - i) * GAP, 1.0e9 + i, {K9B_TAGS[0]: 5.0, K9B_TAGS[1]: 5.0})
                                for i in range(5)])
        (d / "tb" / "INHERITED_FROM.json").write_text(json.dumps({
            "schema": 1, "marker": "gen3_tb_inherit_v1", "parent_run_name": spec.parent_run,
            "parent_run_dir": str(spec.parent_dir), "parent_tb_dir": str(spec.parent_dir / "tb"),
            "fork_step": spec.parent_step, "truncated_at_step": spec.parent_step, "events_file": INHERITED}))
        (d / "launcher_child.full.log").write_bytes(b"")
    write_own_tb(d, own_rows(spec.parent_step, end, gap), (spec.parent_step, end, gap))
    (d / "final_model.zip").write_bytes(f"x75 final {spec.run} leg {spec.leg}".encode())
    (d / G.INTERRUPTED).write_bytes(b"interrupted")
    (d / "latest.txt").write_text("final_model.zip\n")
    for n in (spec.target - 1_000_000 + 150, spec.target + 148):
        (d / "checkpoints" / f"checkpoint_{n}_steps.zip").write_bytes(b"ckpt")
        (d / "checkpoints" / f"checkpoint_{n}_steps.json").write_text(json.dumps({
            "git_hash": G.PIN, "num_timesteps": n, "lr": 1.0e-4, "batch_size": 2048, "grad_accum_steps": 32,
            "n_epochs": 10, "dose": {"rollout_rows": 98_304}, "matchup_hash": G.MATCHUP_HASH}))
    write_record(spec, step=end, **edit)
    # ---- this launch: the child's blocks first, then the chain's rows at the byte sizes it would have read
    pids = PIDS[spec.leg]
    if named is None:
        named = G.INTERRUPTED if restart == "interval" else periodic(spec)
    if between is None:
        between = {None: [], "interval": interval_restart(named, spec.interval_hours * 60.0),
                   "crash": crash_restart(named), "restarting": restarting_restart(named)}[restart]
    loads = {1: spec.model, 2: d / ("checkpoints" if named.startswith("checkpoint_") else "") / named,
             **dict(loaded or {})}
    ents = {1: "0.0125", 2: "0.0125", **dict(ent or {})}
    extras = {1: (), 2: (), **dict(child_extra or {})}
    seed1 = None if learner is False else (spec.seed, began) if learner is True else learner
    log = d / "launcher_child.full.log"
    before = log.stat().st_size
    first_lines = [SEEDED.format(parent=spec.parent_run, step=spec.parent_step)] if spec.form == G.FORK else []
    first_lines += [POOL, RESUMING, EVAL]
    blocks = child_block(d, pids[0], path_of(loads[1]), learner=seed1, ent=ents[1], extra=extras[1],
                         ends={None: "complete", "interval": "interval"}.get(restart, "crash"))
    rows = [[EPOCH, str(pids[0]), G.LAUNCH, str(spec.model), str(before)]]
    shown = [(pids[0], first_lines + list(between))]
    if restart is not None:
        second = child_block(d, pids[1], path_of(loads[2]), learner=(spec.seed, began + 25_000_000), ent=ents[2],
                             extra=extras[2])
        marker = "\n".join(second.split("\n")[:2]) + "\n"          # the chain sees the start after the marker line
        rows.append([str(int(EPOCH) + 21_600), str(pids[1]), G.INTERVAL if restart == "interval" else G.CRASH,
                     named, str(before + len(blocks.encode()) + len(marker.encode()))])
        blocks += second
        shown.append((pids[1], [POOL, RESUMING, EVAL]))
    with open(log, "ab") as fh:
        fh.write(blocks.encode())
    world.job.mkdir(parents=True, exist_ok=True)
    name = f"{spec.run}_to{spec.target // 1_000_000}M"
    leg = Leg(spec, world.job / f"{name}.launcher.log", world.job / f"{name}.dryrun.txt",
              world.job / f"{name}.starts.tsv")
    leg.log.write_text(launcher_lines(d, shown, last=end if last is None else last,
                                      interval=float(spec.interval_hours),
                                      role="fork" if spec.form == G.FORK else "restart"))
    leg.dry.write_text(dry_run_text(spec, began))
    write_rows(leg.starts, rows)
    return leg


def read_rows(path: Path) -> List[List[str]]:
    return [ln.split("\t") for ln in path.read_text().splitlines()]


def write_rows(path: Path, rows: Sequence[Sequence[Any]]) -> None:
    path.write_text("".join("\t".join(str(c) for c in r) + "\n" for r in rows))


def spec_of(world: World, seed: int = 5101, leg: int = 1) -> G.Spec:
    return G.leg_spec(G.run_name(seed), leg, models_dir=world.models, archive_parents=world.archive)


def judged(world: World, seed: int = 5101, leg: int = 1, *, rc: int = 0, mutate: Optional[Mutate] = None,
           **kw: Any) -> Dict[str, Any]:
    """Build leg ``leg`` of the lineage of ``seed``, apply ``mutate(the Leg)``, judge."""
    made = make_leg(world, spec_of(world, seed, leg), **kw)
    if mutate is not None:
        mutate(made)
    return made.judge(rc)


def void_of(rec: Dict[str, Any]) -> Dict[str, List[str]]:
    return {g["guard"]: g["problems"] for g in rec["guards"] if g["status"] == G.VOID}


def by_guard(rec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {g["guard"]: g for g in rec["guards"]}


def block_of(run: Path, pid: int) -> Tuple[int, int]:
    """(begin, end) of ``pid``'s block in the live child log, found WITHOUT the module: the byte position of its
    marker line, and of the next marker line (the file's size when it is the last)."""
    data = (run / "launcher_child.full.log").read_bytes()
    at = data.index(f"(pid {pid}) =====\n".encode())
    begin = data.rindex(b"\n", 0, at) + 1
    nxt = data.find(b"\n===== child attached", at)
    return begin, len(data) if nxt < 0 else nxt + 1


# ---------------------------------------------------------------------------------------------- the registration
def test_the_parameter_set_is_the_registrations():
    """Every restated value against the REGISTERED text. The file lands on main after the registration: a checkout
    without it cannot check this, and that is a failure here, never a skip."""
    path = repo_path(G.PREREG)
    assert path.is_file(), f"{G.PREREG} is not in this checkout: X75's guards ship after the registration"
    raw = path.read_text(encoding="utf-8")
    text = " ".join(raw.split())                # a sentence may wrap; an exact line form is asserted on ``raw``
    # §2.1: the three lineages
    assert list(REGISTERED) == ["rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110"]
    for i, (parent, (step, sha, seed)) in enumerate(REGISTERED.items(), 1):
        assert f"| {i} | `{parent}` | {step:,}, `{sha}` | `{G.run_name(seed)}` | {seed} |" in text
    assert "gen3ai_archive/x75_b1_dose/parents/<parent>/" in text and G.ARCHIVE_SUBDIR == ("x75_b1_dose", "parents")
    # §3: the legs, the pin, the interval
    assert f"**Pin `{G.PIN}`**" in text and G.PIN == X73.PIN
    assert ("**Leg 1 is the FORK** of the parent's 300M final to 350,000,000; **leg 2 is a RESTART** of the fork "
            "run from its own `final_model.zip` to 400,000,000") in text
    assert G.TARGETS == {1: 350_000_000, 2: 400_000_000}
    assert "**`--restart-interval-hours 6`**" in text and G.INTERVAL_HOURS == 6
    # §4.1's two commands, token for token: the block's own lines, `$PIN` and `51NN` filled in
    block = raw[raw.index("### 4.1 The commands"):raw.index("### 4.2 ")]
    block = block[block.index("```bash") + 7:block.rindex("```")].replace("\\\n", " ")
    assert f"PIN={G.PIN}\n" in block
    typed = [shlex.split(ln) for ln in block.splitlines() if ln.startswith("python -m main.launcher ")]
    assert len(typed) == 2 and all(t[:3] == ["python", "-m", "main.launcher"] for t in typed)
    model1, model2 = (Path(t[t.index("--model") + 1]) for t in typed)
    assert model1.is_absolute() and model1.parts[-5:] == ("gen3ai_archive", *G.ARCHIVE_SUBDIR, "rb_b1c_s51NN",
                                                           "final_model.zip")
    assert model2.is_absolute() and model2.parts[-3:] == ("models", "rb_x75_b1c_s51NN", "final_model.zip")
    for seed in (5101, 5102, 5110):
        parent = f"rb_b1c_s{seed}"
        fill = lambda t, n=str(seed)[2:]: [x.replace("$PIN", G.PIN).replace("51NN", "51" + n) for x in t[3:]]  # noqa: E731
        one = G.Spec(run=G.run_name(seed), seed=seed, leg=1, form=G.FORK, target=G.TARGETS[1], parent_run=parent,
                     parent_step=0, parent_sha256="-", parent_dir=model1.parent.parent / parent,
                     models=model2.parent.parent, interval_hours=G.INTERVAL_HOURS, log_level="periodic",
                     standin=False)
        assert G.registered_argv(one) == fill(typed[0])
        assert " ".join(G.registered_argv(one)[:4] + G.registered_argv(one)[6:]) == (
            f"--restart-interval-hours 6 --pin-commit {G.PIN} --steps 350000000 --device cuda --log-level periodic "
            f"--seed {seed} --run-name rb_x75_b1c_s{seed}")
        two = dataclasses.replace(one, leg=2, form=G.RESTART, target=G.TARGETS[2])
        assert G.registered_argv(two) == fill(typed[1])
        assert " ".join(G.registered_argv(two)[:4] + G.registered_argv(two)[6:]) == (
            f"--restart-interval-hours 6 --pin-commit {G.PIN} --steps 400000000 --device cuda --log-level periodic")
        assert G.registered_argv(two, first=True) == G.registered_argv(one)
    # §11: the VOID list's numbers and strings
    assert "the newest checkpoint within 98,304 steps of it" in text and G.ONE_ROLLOUT == 98_304
    assert ("K9(b) not PASS over the fork run's OWN rows through the leg's step, by the X35 kit's reader "
            "(`main.x35.batch.k9b_read`, which cuts at the fork step") in text
    assert "or `pin_history` holds more than one entry, or a torch other than `2.8.0+cu126`" in text
    assert G.TORCH == "2.8.0+cu126"
    assert f"carries a hash other than `{G.MATCHUP_HASH}`" in text and G.MATCHUP_HASH == "fb823b7177"
    assert "the pool-seed record is not schema 2 with 20 snapshots seeded from the archive parent" in text
    assert (G.POOL_SEED_SCHEMA, G.POOL_SNAPSHOTS) == (2, 20)
    assert "`ent_coef` other than 0.0125 in `metadata.json` or its `cli_args`" in text and G.ENT_COEF == 0.0125
    assert "reading other than 10 epochs and an effective batch of 65,536" in text
    assert (G.N_EPOCHS, G.EFFECTIVE_BATCH) == (10, 65_536)
    # §11 (a)-(c) and §16.6: the lines of a child start, each in the registration's exact form
    interval = G.INTERVAL_FORMAT.format(minutes=G.INTERVAL_HOURS * 60.0)
    assert interval == "Restart interval (360.0m) elapsed — restarting at rollout boundary"
    assert raw.count(f"`♻️  {interval}`") == 2                                           # §11 (b), §16.6 item 1
    assert f"`✅ Restarting from {G.INTERRUPTED}`" in raw and G.INTERRUPTED == "final_model_interrupted.zip"
    assert G.RESTART_RE.search(f"[13:59:42] ✅ Restarting from {G.INTERRUPTED}").group(1) == G.INTERRUPTED
    assert "A child start is the launcher-log line `✅ Child PID <n> started`." in text
    assert G.START_RE.search("[06:26:49] ✅ Child PID 1756511 started").group(1) == "1756511"
    assert "the launcher's `Restarting from <file>` line must name the file" in text
    assert ("At that line the chain records, in `<leg>.starts.tsv`: the time, the PID, the kind of start, the "
            "file loaded, and the byte size of `models/<fork run>/launcher_child.full.log` at that moment (0 if "
            "it does not exist yet): the OFFSET.") in text
    assert (G.LAUNCH, G.INTERVAL, G.CRASH) == ("launch", "interval", "crash")
    # §4.3 and §16.6 item 2: the table row and the two forbidden strings, exact
    assert f"the hyperparameter table's row `{G.CTL_ROW}` and no" in raw
    assert f"`{G.CTL_ROW}` is present; the string `{G.MAGNET_LINE}` is absent; the string" in raw
    assert f"`{G.VERSION_FATAL}` is absent" in raw
    assert (G.CTL_ROW, G.MAGNET_LINE, G.VERSION_FATAL) == (
        "|    ent_coef   | 0.0125   |", "[MAGNET] --magnet-kl-coef", "[ModelVersion] FATAL")
    # §16.6 item 3: leg 1's first start
    assert f"a line `{G.SEED_LINE.format(seed='<i>')}` in the child log that holds `{G.SEED_AT.split('{')[0]}<the" in text
    assert "`schema` 2, `n_snapshots` 20, `dropped_steps` empty" in text
    # §16.9 step 2 and §16.11: the CLI, the exit codes, the nine numbered guards in the record's order
    assert ("`python -m main.x75.guards leg --run <fork run> --leg <1 or 2> --launcher-log <leg>.launcher.log --rc 0 "
            "--dry-run <leg>.dryrun.txt --starts <leg>.starts.tsv --out <leg>.guards.json` exits 0 (§16.11). Exit 3 "
            "is a VOID: HOLD.") in text
    assert "exit codes (0 no guard VOID · 3 a VOID · 2 usage)" in text
    assert (G.EXIT_OK, G.EXIT_VOID, G.EXIT_USAGE) == (0, 3, 2)
    spec = text[text.index("### 16.11 The guard reader"):text.index("### 16.12 The archive step")]
    assert "A guard that cannot be read is VOID." in spec
    numbered = re.findall(r" (\d)\. ((?:`\w+`(?: and )?)+)(?: \(leg 1\))?:", spec)
    assert [n for n, _names in numbered] == [str(i) for i in range(1, 10)]
    assert tuple(name for _n, names in numbered for name in re.findall(r"`(\w+)`", names)) == G.GUARDS
    assert "6. `pool_seed` and `inherit` (leg 1):" in spec and G.LEG1_ONLY == ("pool_seed", "inherit")
    assert "the newest checkpoint within 98,304 steps of the last step and not past it" in spec
    assert "`pin_history` is ONE entry at it, torch `2.8.0+cu126`" in spec
    assert "leg 2: the dry run's `RESTART of` line" in spec
    assert "`magnet_kl_coef` 0.0 or absent and no `final_model.magnet.pt`" in spec
    assert "`fork_lr` None and `lr_frozen` false in the `dose` block" in spec
    assert "`lr_median`, `lr_last`, the entropy's last-20 mean, `time/fps`" in spec


def test_the_restated_readers_are_the_kits_and_x73s():
    from main.x35 import batch as B
    from main.x35.kit import POOL_SEED_SCHEMA
    from main.x72 import floor as X72

    assert B.K9B_CEILINGS == {"judged_max": 1e-3, "p99": 1e-4} and tuple(B.K9B_TAGS.values()) == K9B_TAGS
    assert G.POOL_SEED_SCHEMA == POOL_SEED_SCHEMA and X72.TAG == ENT_TAG
    assert G.GUARDS == ("finished", "k9b", "pin", "parent", "starts", "pool_seed", "inherit", "matchup", "lever",
                        "dose") and set(G.CHECKS) == set(G.GUARDS)
    assert G.standins() == {"rb_x73_ctl_s7361": (7361, "rb_b1c_s5101"), "rb_x73_ctl_s7362": (7362, "rb_b1c_s5102"),
                            "rb_x73_ctl_s7363": (7363, "rb_b1c_s5110")}
    assert G.STANDIN_TARGET == 320_000_000 and G.STANDIN_INTERVAL_HOURS == 24
    assert list(REGISTERED) == list(X73.PARENTS) and (G.COVER_NUM, G.COVER_DEN) == (9, 10)
    assert [G.run_name(v[2]) for v in REGISTERED.values()] == ["rb_x75_b1c_s5101", "rb_x75_b1c_s5102",
                                                              "rb_x75_b1c_s5110"]


# -------------------------------------------------------------------------------------------------- the clean legs
@pytest.mark.parametrize("seed, leg", [(5101, 1), (5101, 2), (5102, 1), (5110, 2)])
def test_a_clean_leg_with_an_interval_restart_passes_every_guard(world, seed, leg):
    rec = judged(world, seed, leg)
    assert void_of(rec) == {} and rec["void"] is False and rec["void_guards"] == []
    ten = ["finished", "k9b", "pin", "parent", "starts", "pool_seed", "inherit", "matchup", "lever", "dose"]
    assert [g["guard"] for g in rec["guards"]] == (ten if leg == 1 else [g for g in ten
                                                                         if g not in ("pool_seed", "inherit")])
    assert all(g["status"] == "PASS" and g["problems"] == [] for g in rec["guards"])
    parent = f"rb_b1c_s{seed}"
    step, sha, _seed = world.table[parent]
    run = world.models / f"rb_x75_b1c_s{seed}"
    assert (rec["schema"], rec["registration"], rec["run"], rec["seed"], rec["leg"], rec["pin"], rec["standin"]) == (
        "x75_void_guards_v1", G.PREREG, run.name, seed, leg, G.PIN, False)
    assert rec["target"] == {1: 350_000_000, 2: 400_000_000}[leg]
    assert rec["parent"] == {"run": parent, "sha256": sha, "step": step, "dir": str(world.archive / parent)}
    assert rec["final_sha256"] == sha256_file(run / "final_model.zip")
    by = by_guard(rec)
    last = rec["target"] + PAST
    # the launch, then the interval restart: each start loaded the file its kind allows
    first = world.archive / parent / "final_model.zip" if leg == 1 else run / "final_model.zip"
    got = by["starts"]
    assert (got["rows"], got["launcher_starts"], got["banned_lines"]) == (2, list(PIDS[leg]), 0)
    assert [(s["start"], s["pid"], s["kind"], s["launcher_shows"], s["row_file"], s["launcher_named"], s["loaded"],
             s["ent_coef_rows"]) for s in got["starts"]] == [
        (1, PIDS[leg][0], "launch", "launch", str(first), None, [str(first)], ["0.0125"]),
        (2, PIDS[leg][1], "interval", "interval", "final_model_interrupted.zip", "final_model_interrupted.zip",
         [str(run / "final_model_interrupted.zip")], ["0.0125"])]
    for s, pid in zip(got["starts"], PIDS[leg]):
        begin, end = block_of(run, pid)
        assert s["block"][0] == "launcher_child.full.log" and s["block"][1] == begin
        assert begin - 1 <= s["offset"] <= end
    assert ("learner_seed" in got["starts"][0]) is (leg == 1)
    # K9(b): the fork's OWN rows only, although the inherited rows sit at 5.0, far over both ceilings
    k = by["k9b"]
    rows = len(own_rows(step, last))
    assert k["k9b"]["verdict"] == "PASS" and k["k9b"]["fork_step"] == step
    assert k["k9b"]["rows_after_fork"] == {"judged_max": rows, "p99": rows} and k["judged_rows"] == rows
    assert k["steps_since_fork"] == last - step and rows * 98_304 * 10 >= 9 * (last - step)
    assert (by["finished"]["last_step"], by["finished"]["newest_checkpoint"], by["finished"]["restarts"]) == (
        last, rec["target"] + 148, 1)
    assert by["pin"]["pin_history"] == [G.PIN] and by["pin"]["pin_history_torch"] == ["2.8.0+cu126"]
    assert by["parent"]["dry_run_role"] == [f"{'FORK' if leg == 1 else 'RESTART'} of "
                                            f"{world.archive / parent if leg == 1 else run}"]
    assert by["parent"]["lineage_role"] == "fork"
    if leg == 1:
        assert by["pool_seed"]["startup_filter"] == [step] and by["pool_seed"]["n_snapshots"] == 20
        assert by["inherit"] == {"guard": "inherit", "status": "PASS", "problems": [], "parent_run_name": parent,
                                 "parent_run_dir": str(world.archive / parent), "fork_step": step,
                                 "truncated_at_step": step}
        assert by["parent"]["sidecars_off_pin"] == 0
    assert (by["dose"]["n_epochs"], by["dose"]["effective_batch"]) == (10, 65_536)
    assert by["matchup"]["matchup_hashes"] == ["fb823b7177"]
    assert by["lever"]["dose_block"] == {"fork_lr": None, "lr_frozen": False} and by["lever"]["cli_seed"] == seed
    # REPORTED, never a guard
    rep = rec["reported"]
    assert set(rep) == {"learning_rate", "lr_median", "lr_last", "entropy_last20", "fps", "torch_version",
                        "init_num_threads", "num_timesteps", "argv_differs"}
    assert rep["argv_differs"] == {"original_command": None, "launcher_command": None}
    assert (rep["torch_version"], rep["init_num_threads"], rep["num_timesteps"]) == ("2.8.0+cu126", 1, last)
    assert (rep["lr_median"], rep["lr_last"]) == (1.0e-4, 1.0e-4)
    began = step if leg == 1 else 350_000_000 + PAST
    assert rep["learning_rate"] == {"leg_began_at": began, "lr_first": 1.0e-4,
                                    "lr_first_at": rec["target"] - 1_000_000 + 150,
                                    "lr_before": 1.25e-4 if leg == 1 else 1.0e-4}
    assert rep["fps"]["launcher_log_fps"] == 1305 and rep["fps"]["tb_time_fps_last"] == 1300.0
    assert isinstance(rep["entropy_last20"], dict), rep["entropy_last20"]
    assert rec["inputs"] == {"launcher_log": str(world.job / f"{run.name}_to{rec['target'] // 1_000_000}M.launcher.log"),
                             "launcher_rc": 0,
                             "dry_run": str(world.job / f"{run.name}_to{rec['target'] // 1_000_000}M.dryrun.txt"),
                             "starts": str(world.job / f"{run.name}_to{rec['target'] // 1_000_000}M.starts.tsv"),
                             "run_dir": str(run), "models_dir": str(world.models)}


def test_a_launch_with_no_restart_passes_too(world):
    rec = judged(world, 5102, 2, restart=None)
    assert void_of(rec) == {}
    assert [(s["kind"], s["launcher_shows"]) for s in by_guard(rec)["starts"]["starts"]] == [("launch", "launch")]


# ------------------------------------------------------------------------------------------ each guard, VOID alone
def _file(which: str, leg: Leg) -> Path:
    return {"log": leg.log, "dry": leg.dry, "starts": leg.starts, "child": leg.run / "launcher_child.full.log",
            "rot": leg.run / "launcher_child.full.log.1"}[which]


def _rm(name: str) -> Mutate:
    return lambda leg: (leg.run / name).unlink()


def _write(name: str, data: bytes) -> Mutate:
    return lambda leg: (leg.run / name).write_bytes(data)


def _edit_json(rel: str, **kv: Any) -> Mutate:
    def go(leg: Leg) -> None:
        doc = json.loads((leg.run / rel).read_text())
        doc.update(kv)
        (leg.run / rel).write_text(json.dumps(doc))
    return go


def _append(which: str, text: str) -> Mutate:
    """Append a line (to the child log: into this launch's LAST block; no OFFSET moves)."""
    def go(leg: Leg) -> None:
        p = _file(which, leg)
        p.write_text((p.read_text() if p.is_file() else "") + text + "\n")
    return go


def _replace(which: str, old: str, new: str, every: bool = False) -> Mutate:
    """Replace ``old`` in the launcher log, the dry run or the starts file: its LAST occurrence, or ``every`` one.
    (Never the child log: a fault there is a ``make_leg`` argument, so the OFFSETs stay the chain's.)"""
    assert which != "child"

    def go(leg: Leg) -> None:
        p = _file(which, leg)
        sub = {"<run>": str(leg.run), "<models>": str(leg.spec.models)}
        old_, new_ = old, new
        for k, v in sub.items():
            old_, new_ = old_.replace(k, v), new_.replace(k, v)
        text = p.read_text()
        assert old_ in text, (old_, p)
        head, _sep, tail = text.rpartition(old_)
        p.write_text(text.replace(old_, new_) if every else head + new_ + tail)
    return go


COLS = {"epoch": 0, "pid": 1, "kind": 2, "file": 3, "offset": 4}


def _row(n: int, **cols: Any) -> Mutate:
    """Rewrite columns of row ``n`` (from 1) of the starts file; a callable gets the Leg."""
    def go(leg: Leg) -> None:
        rows = read_rows(leg.starts)
        for k, v in cols.items():
            v = v(leg) if callable(v) else v
            rows[n - 1][COLS[k]] = str(v).replace("<run>", str(leg.run)).replace("<models>", str(leg.spec.models))
        write_rows(leg.starts, rows)
    return go


def _rows(edit: Callable[[List[List[str]]], Sequence[Sequence[Any]]]) -> Mutate:
    return lambda leg: write_rows(leg.starts, edit(read_rows(leg.starts)))


def _both(*steps: Mutate) -> Mutate:
    return lambda leg: [s(leg) for s in steps]


def _spike(leg: Leg) -> None:
    rows = own_rows(leg.spec.parent_step, leg.spec.target + PAST)
    step, wall, tags = rows[40]
    rows[40] = (step, wall, dict(tags, **{K9B_TAGS[0]: 2e-3}))
    write_tb(leg.run, OWN, rows)


CKPT = "checkpoints/checkpoint_350000148_steps"
CKPT2 = "checkpoints/checkpoint_400000148_steps"
P1, P2 = "checkpoint_349000150_steps.zip", "checkpoint_399000150_steps.zip"      # periodic(leg 1), periodic(leg 2)

EACH: List[Tuple[int, Dict[str, Any], str, str]] = [
    # ---- finished
    (1, {"rc": 1}, "finished", "the launcher exited 1, not 0"),
    (2, {"rc": -15}, "finished", "the launcher exited -15, not 0"),
    (1, {"last": 349_999_999}, "finished", "Last step 349,999,999 is short of the target 350,000,000"),
    (2, {"last": 399_999_999}, "finished", "short of the target 400,000,000"),
    (1, {"mutate": _rm("final_model.zip")}, "finished", "final_model.zip ABSENT"),
    (1, {"mutate": _rm(CKPT + ".zip")}, "finished", "the newest checkpoint 349000150 is not within 98,304"),
    (2, {"mutate": _rm(CKPT2 + ".zip")}, "finished", "the newest checkpoint 399000150 is not within 98,304"),
    (1, {"last": 350_000_147}, "finished", "the newest checkpoint 350000148 is not within"),      # past the last step
    (1, {"last": 350_000_148 + 98_305}, "finished", "the newest checkpoint 350000148 is not within"),
    # ---- K9(b)
    (1, {"mutate": _spike}, "k9b", "K9(b) is VOID, not PASS: judged_max"),
    (1, {"mutate": _rm("tb/" + OWN)}, "k9b", "K9(b) is INCONCLUSIVE, not PASS"),
    (2, {"mutate": _append("rot", "FATAL: a NON-FINITE |d log pi| at update 7")}, "k9b",
     "the child log carries 'FATAL: a NON-FINITE |d log pi|' (launcher_child.full.log.1)"),
    (1, {"gap": 110_000}, "k9b", "under 9/10 of them"),
    (2, {"gap": 120_000}, "k9b", "under 9/10 of them"),
    # ---- the pin
    (1, {"mutate": _append("log", f"[16:00:00] 📌 --pin-commit {OTHER_PIN} → {OTHER_PIN}")}, "pin",
     "the launcher log names pin(s) ['15136b61', '9e97cad5'], not 15136b61 only"),
    (2, {"mutate": _replace("log", "--pin-commit", "--pin-kommit")}, "pin", "the launcher log names pin(s) none"),
    (2, {"pins": [G.PIN, G.PIN]}, "pin", "not ONE entry at 15136b61"),
    (2, {"pins": [G.PIN, OTHER_PIN]}, "pin", "pin_history holds ['15136b61', '9e97cad5']"),
    (2, {"pins": []}, "pin", "pin_history holds nothing"),
    (1, {"torch": "2.8.0+cu128"}, "pin", "metadata.json torch_version is '2.8.0+cu128', not 2.8.0+cu126"),
    (2, {"pin_torch": "2.9.0+cu126"}, "pin", "pin_history records torch ['2.9.0+cu126']"),
    # ---- the parent: leg 1 the role line, the lineage record, the sidecar audit; leg 2 the role line
    (1, {"mutate": _replace("dry", "parents/rb_b1c_s5101", "parents/rb_b1c_s5102", every=True)}, "parent",
     "the dry run's role line(s)"),
    (1, {"mutate": _replace("dry", "FORK of", "RESTART of")}, "parent", "is not 'FORK of"),
    (1, {"mutate": _replace("dry", "  role        :", "  rôle        :")}, "parent", "role line(s) none"),
    (1, {"mutate": _append("dry", "  role        : FORK of /somewhere/else")}, "parent", "the dry run's role line(s)"),
    (2, {"mutate": _replace("dry", "RESTART of", "FORK of")}, "parent", "is not 'RESTART of"),
    (2, {"mutate": _replace("dry", "RESTART of <run>", "RESTART of <run>_other")}, "parent", "is not 'RESTART of"),
    (2, {"mutate": _replace("dry", "RESTART of <run>", "RESTART of <models>/rb_x75_b1c_s5102")}, "parent",
     "is not 'RESTART of"),
    (1, {"mutate": _edit_json(CKPT + ".json", git_hash=OTHER_PIN)}, "parent", "1 of 2 sidecar(s) off the run's pin"),
    (1, {"parent_sha": "0" * 64}, "parent", "the wrong parent"),
    (1, {"parent_run": "rb_b1c_s5102"}, "parent", "the wrong parent"),
    (1, {"role": "restart"}, "parent", "the lineage record is role 'restart'"),
    (1, {"fork_step": 300_000_000}, "parent", "lineage.fork_step is 300000000, not the parent final's step"),
    (1, {"parent_steps": 300_000_000}, "parent",
     "lineage.fork_parent.num_timesteps is 300000000, not the parent final's step 300,029,001"),
    (1, {"lineage_dir": "MODELS/rb_b1c_s5101"}, "parent", "the fork was not made from the registered directory"),
    # ---- the starts (the whole table of files, kinds, rows and OFFSETs is below)
    (2, {"loaded": {2: f"<run>/checkpoints/{P2}"}}, "starts",
     "start 2 (pid 5202, interval): the child loaded"),
    (1, {"loaded": {1: "<models>/rb_b1c_s5101/final_model.zip"}}, "starts", "not the argv's --model"),
    (1, {"ent": {2: None}}, "starts", "start 2 (pid 4102, interval): the hyperparameter table's ent_coef row(s) read none"),
    (2, {"ent": {1: "0.05"}}, "starts", "start 1 (pid 5201, launch): the hyperparameter table's ent_coef row(s) read ['0.05']"),
    (1, {"mutate": _append("log", MAGNET)}, "starts",
     "a '[MAGNET] --magnet-kl-coef' or '[ModelVersion] FATAL' line in this launch (1)"),
    (2, {"child_extra": {2: [VERSION_FATAL]}}, "starts", "[ModelVersion] FATAL: config 170 vs 161"),
    (1, {"mutate": _row(2, pid=4199)}, "starts", "the starts file holds 2 row(s) (pids [4101, 4199])"),
    (2, {"mutate": _row(2, kind="crash")}, "starts", "the launcher log shows this start as interval"),
    (1, {"mutate": _row(2, offset=lambda leg: block_of(leg.run, 4102)[1] + 1)}, "starts", "is outside pid 4102's block"),
    (1, {"learner": False}, "starts", "no '[LearnerSeed] --seed 5101:' line holding 'for the segment at step 300,029,001'"),
    # ---- the pool seed (leg 1)
    (1, {"mutate": _rm("snapshots/pool_seed.json")}, "pool_seed", "unreadable"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", schema=1)}, "pool_seed", "schema 1 != 2"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", parent_run_name="rb_b1c_s5102")}, "pool_seed",
     "seeded from 'rb_b1c_s5102', not rb_b1c_s5101"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", fork_step=None)}, "pool_seed", "fork_step is NULL"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", fork_step=300_000_000)}, "pool_seed",
     "fork_step 300000000 != the parent final's step 300029001"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", snapshots=SNAPSHOTS[:19] + ["snapshot_000301000000.zip"])},
     "pool_seed", "seeded snapshot(s) later than fork_step"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", snapshots=SNAPSHOTS[:19], n_snapshots=19)}, "pool_seed",
     "19 snapshot(s) seeded (n_snapshots 19), not 20"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", dropped_steps=[301_000_000])}, "pool_seed",
     "dropped_steps is [301000000], not empty"),
    (1, {"mutate": _edit_json("snapshots/pool_seed.json", parent_run_dir="<the run dir's parent>")}, "pool_seed",
     "seeded from the directory"),
    (1, {"mutate": _replace("log", "[step filter <= ", "[step filtre <= ")}, "pool_seed", "no startup"),
    (1, {"mutate": _replace("log", "[step filter <= 300029001", "[step filter <= 300000000")}, "pool_seed",
     "the startup line's step filter [300000000] != the parent final's step 300029001"),
    (1, {"mutate": _append("log", "[pool] step filter OFF")}, "pool_seed", "the step filter is OFF"),
    # ---- the inheritance record (leg 1)
    (1, {"mutate": _rm("tb/INHERITED_FROM.json")}, "inherit", "unreadable"),
    (1, {"mutate": _edit_json("tb/INHERITED_FROM.json", parent_run_name="rb_b1c_s5110")}, "inherit",
     "tb/INHERITED_FROM.json names the parent 'rb_b1c_s5110'"),
    (1, {"mutate": _edit_json("tb/INHERITED_FROM.json", parent_run_dir="MODELS/rb_b1c_s5101")}, "inherit",
     "tb/INHERITED_FROM.json names the directory"),
    (1, {"mutate": _edit_json("tb/INHERITED_FROM.json", truncated_at_step=300_000_000)}, "inherit",
     "tb/INHERITED_FROM.json truncated_at_step is 300000000"),
    # ---- the matchup
    (1, {"matchups": [{"hash": "0123456789", "spec": MATCHUP_SPEC}]}, "matchup",
     "the last matchup_history hash is '0123456789', not the parents' fb823b7177"),
    (2, {"matchups": [{"hash": G.MATCHUP_HASH, "spec": MATCHUP_SPEC}, {"hash": "0123456789", "spec": {}}]},
     "matchup", "the last matchup_history hash is '0123456789'"),
    (1, {"matchups": []}, "matchup", "no matchup_history entry"),
    (2, {"matchups": DROP}, "matchup", "no matchup_history entry"),
    # ---- the lever: there is none
    (1, {"ent_coef": 0.05}, "lever", "metadata.json ent_coef is 0.05, not 0.0125"),
    (2, {"cli_ent": 0.0}, "lever", "cli_args.ent_coef is 0.0, not 0.0125"),
    (1, {"kl": 0.05}, "lever", "model_config.json magnet_kl_coef is 0.05, not 0.0 or absent"),
    (2, {"md_kl": 0.05}, "lever", "metadata.json magnet_kl_coef is 0.05"),
    (1, {"cli_kl": "0.05"}, "lever", "cli_args magnet_kl_coef is '0.05', not 0.0 or absent"),
    (2, {"mutate": _write("final_model.magnet.pt", b"m")}, "lever", "a magnet sidecar (final_model.magnet.pt)"),
    (1, {"mutate": _write(CKPT + ".magnet.pt", b"m")}, "lever", "a magnet sidecar (checkpoints/"),
    (1, {"cli_seed": 7361}, "lever", "cli_args.seed is 7361, not the lineage's 5101"),
    (2, {"cli_seed": None}, "lever", "cli_args.seed is None, not the lineage's 5101"),
    (1, {"dose": dict(DOSE_BLOCK, fork_lr=5.6e-05)}, "lever", "fork_lr 5.6e-05, lr_frozen False, not None and false"),
    (2, {"dose": dict(DOSE_BLOCK, lr_frozen=True)}, "lever", "fork_lr None, lr_frozen True, not None and false"),
    (1, {"dose": DROP}, "lever", "no dose block with fork_lr and lr_frozen"),
    (2, {"dose": {"fork_lr": None}}, "lever", "no dose block with fork_lr and lr_frozen"),
    # ---- the dose
    (1, {"mutate": _edit_json(CKPT + ".json", n_epochs=8)}, "dose", "main.dose reads 8 epochs"),
    (2, {"mutate": _edit_json(CKPT2 + ".json", grad_accum_steps=16)}, "dose", "effective batch 32768"),
]


@pytest.mark.parametrize("leg, kw, guard, why", EACH, ids=[f"{g}-leg{leg}-{i}" for i, (leg, _k, g, _w) in
                                                          enumerate(EACH)])
def test_each_guard_goes_void_on_its_own(world, leg, kw, guard, why):
    """THE FAILING-ON-REVERT TABLE: one fault, exactly one guard VOID (the clean legs above are the same legs
    without the fault)."""
    rec = judged(world, 5101, leg, **kw)
    bad = void_of(rec)
    assert rec["void"] is True and rec["void_guards"] == [guard], bad
    assert any(why in p for p in bad[guard]), bad


def test_every_guard_has_a_case_that_voids_it_alone():
    assert {g for leg, _kw, g, _why in EACH if leg == 1} == set(G.GUARDS)
    assert {g for leg, _kw, g, _why in EACH if leg == 2} == set(G.GUARDS) - set(G.LEG1_ONLY)


def test_leg_2_reads_neither_the_pool_seed_nor_the_inheritance_record_nor_the_lineage(world):
    """§16.11 item 6 is leg 1's, and item 4's leg-2 half is the role line: the records a restart cannot change are
    not re-judged on leg 2 (the lineage is REPORTED in the ``parent`` guard's facts)."""
    rec = judged(world, 5101, 2, parent_run="rb_b1c_s5102", role="restart", mutate=_both(
        _rm("snapshots/pool_seed.json"), _rm("tb/INHERITED_FROM.json"),
        _edit_json(CKPT2 + ".json", git_hash=OTHER_PIN)))
    assert [g["guard"] for g in rec["guards"]] == ["finished", "k9b", "pin", "parent", "starts", "matchup", "lever",
                                                   "dose"]
    assert void_of(rec) == {}
    assert by_guard(rec)["parent"]["lineage_role"] == "restart"


def test_an_inheritance_record_at_another_step_takes_the_k9b_cut_with_it(world):
    """The X35 kit's reader cuts at ``tb/INHERITED_FROM.json``'s fork step (the lineage record's when that file is
    gone): a record at another step means the rows judged are not the fork's own, so ``k9b`` goes VOID beside
    ``inherit``."""
    rec = judged(world, 5101, 1, mutate=_edit_json("tb/INHERITED_FROM.json", fork_step=300_000_000))
    assert rec["void_guards"] == ["k9b", "inherit"]
    assert void_of(rec)["inherit"] == ["tb/INHERITED_FROM.json fork_step is 300000000, not the parent final's step "
                                       "300029001"]
    assert "the K9(b) reader cut at step 300000000, not the parent's 300029001" in void_of(rec)["k9b"][0]


# ----------------------------------------------------- the starts: each allowed and each forbidden file, by kind
def starts_of(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    return by_guard(rec)["starts"]["starts"]


def only_starts(rec: Dict[str, Any], why: str) -> None:
    bad = void_of(rec)
    assert rec["void_guards"] == ["starts"], bad
    assert any(why in p for p in bad["starts"]), bad


LAUNCH_OK: List[Tuple[int, Dict[str, Any]]] = [
    (1, {}),                                                                # the archive parent's final
    (2, {}),                                                                # the fork run's own final
    (2, {"loaded": {1: "models/rb_x75_b1c_s5101/final_model.zip"}}),        # ... printed as a relative --model
    (2, {"mutate": _row(1, file="models/rb_x75_b1c_s5101/final_model.zip")}),
]
LAUNCH_BAD: List[Tuple[int, Dict[str, Any], str]] = [
    # leg 1: the parent's RUN-DIR final (X73's form: the same bytes, not the registered file), another lineage's
    (1, {"loaded": {1: "<models>/rb_b1c_s5101/final_model.zip"}},
     "start 1 (pid 4101, launch): the child loaded"),
    (1, {"mutate": _row(1, file="<models>/rb_b1c_s5101/final_model.zip")}, "start 1 (pid 4101, launch): the row names"),
    (1, {"loaded": {1: "<archive>/rb_b1c_s5102/final_model.zip"}}, "not the argv's --model"),
    (1, {"loaded": {1: "<run>/final_model.zip"}}, "not the argv's --model"),
    # leg 2: anything but the fork run's own final
    (2, {"loaded": {1: "<run>/checkpoints/checkpoint_350000148_steps.zip"}}, "not the argv's --model"),
    (2, {"loaded": {1: f"<run>/{G.INTERRUPTED}"}}, "not the argv's --model"),
    (2, {"loaded": {1: "<archive>/rb_b1c_s5101/final_model.zip"}}, "not the argv's --model"),
    (2, {"loaded": {1: "models/rb_x75_b1c_s5102/final_model.zip"}}, "not the argv's --model"),
    (2, {"mutate": _row(1, file=f"<run>/{G.INTERRUPTED}")}, "start 1 (pid 5201, launch): the row names"),
    (2, {"mutate": _row(1, file="final_model.zip")}, "the row names final_model.zip"),       # a bare name: no path
    # no load line, or two
    (2, {"loaded": {1: None}}, "start 1 (pid 5201, launch) printed 0 'Loading existing model from' line(s), not one"),
    (1, {"loaded": {1: ["<archive>/rb_b1c_s5101/final_model.zip", "<archive>/rb_b1c_s5101/final_model.zip"]}},
     "printed 2 'Loading existing model from' line(s), not one"),
]


@pytest.mark.parametrize("leg, kw", LAUNCH_OK)
def test_a_launch_may_load_the_argvs_model(world, leg, kw):
    rec = judged(world, 5101, leg, **kw)
    assert void_of(rec) == {}
    assert starts_of(rec)[0]["relative"] is ("loaded" in kw)


@pytest.mark.parametrize("leg, kw, why", LAUNCH_BAD)
def test_a_launch_that_loaded_or_recorded_another_file_is_void(world, leg, kw, why):
    only_starts(judged(world, 5101, leg, **kw), why)


INTERVAL_OK: List[Tuple[int, Dict[str, Any]]] = [
    (1, {}), (2, {}),
    (2, {"mutate": _row(2, file=f"<run>/{G.INTERRUPTED}")}),                # the row may hold the path
    (2, {"loaded": {2: f"models/rb_x75_b1c_s5101/{G.INTERRUPTED}"}}),       # the child may print it relative
]
INTERVAL_BAD: List[Tuple[int, Dict[str, Any], str]] = [
    # the child loaded another file than the run's own interrupted save
    (2, {"loaded": {2: "<run>/final_model.zip"}}, "start 2 (pid 5202, interval): the child loaded"),
    (1, {"loaded": {2: "<run>/final_model.zip"}}, "not the run's own final_model_interrupted.zip"),
    (2, {"loaded": {2: f"<run>/checkpoints/{P2}"}}, "not the run's own final_model_interrupted.zip"),
    (2, {"loaded": {2: f"<run>_other/{G.INTERRUPTED}"}}, "not the run's own final_model_interrupted.zip"),
    (1, {"loaded": {2: f"<archive>/rb_b1c_s5101/{G.INTERRUPTED}"}}, "not the run's own final_model_interrupted.zip"),
    (2, {"loaded": {2: None}}, "start 2 (pid 5202, interval) printed 0"),
    # the launcher named another file after the interval line, although the child and the row agree with it
    (2, {"named": P2}, f"'Restarting from' ['{P2}'] (crash lines: []), not 'Restarting from "
                       f"final_model_interrupted.zip' alone"),
    (1, {"named": "final_model.zip"}, "not 'Restarting from final_model_interrupted.zip' alone"),
    # the interval line with no 'Restarting from' line, or with a crash line as well
    (2, {"between": interval_restart()[:2]}, "'Restarting from' nothing"),
    (2, {"between": interval_restart() + crash_restart(G.INTERRUPTED)},
     f"(crash lines: ['{G.INTERRUPTED}'])"),
    (2, {"between": interval_restart() + ["[13:59:43] ✅ Restarting from final_model.zip"]},
     "'Restarting from' ['final_model_interrupted.zip', 'final_model.zip']"),
    # the row names another file
    (2, {"mutate": _row(2, file=P2)}, f"start 2 (pid 5202, interval): the row names {P2}, not "
                                      f"final_model_interrupted.zip"),
    (1, {"mutate": _row(2, file="final_model.zip")}, "the row names final_model.zip"),
]


@pytest.mark.parametrize("leg, kw", INTERVAL_OK)
def test_an_interval_restart_may_load_the_runs_own_interrupted_save(world, leg, kw):
    rec = judged(world, 5101, leg, **kw)
    assert void_of(rec) == {}
    second = starts_of(rec)[1]
    assert (second["kind"], second["launcher_shows"], second["launcher_named"]) == (
        "interval", "interval", "final_model_interrupted.zip")


@pytest.mark.parametrize("leg, kw, why", INTERVAL_BAD)
def test_an_interval_restart_from_another_file_is_void(world, leg, kw, why):
    only_starts(judged(world, 5101, leg, **kw), why)


def test_an_interval_restart_from_the_interrupted_save_does_not_void_leg_2(world):
    """THE RULED CASE (PREREG §11 (b)): after an interval restart the child loads the run's own
    ``final_model_interrupted.zip``. The draft's rule ("its own final or its newest periodic checkpoint") would
    have VOIDed every leg 2, and every leg 1 too: a ≈ 10.4 h leg holds one 6 h interval."""
    rec = judged(world, 5101, 2)
    assert rec["void"] is False and by_guard(rec)["starts"]["status"] == "PASS"
    second = starts_of(rec)[1]
    assert second["launcher_shows"] == "interval" and second["loaded"][0].endswith("/final_model_interrupted.zip")
    # ... and the draft's two files ARE a VOID at an interval restart
    for other in ("<run>/final_model.zip", "<run>/checkpoints/checkpoint_400000148_steps.zip"):
        only_starts(judged(world, 5101, 2, loaded={2: other}), "not the run's own final_model_interrupted.zip")


#: the two line forms of a crash restart: the pin's own, and the one §16.6 item 1 names
FORMS = ("crash", "restarting")
CRASH_FILES = ("<periodic>", "final_model_exception.zip", G.INTERRUPTED, "final_model.zip")


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("named", CRASH_FILES)
@pytest.mark.parametrize("leg", [1, 2])
def test_a_crash_restart_may_load_the_file_the_launcher_named_in_the_runs_own_dir(world, leg, form, named):
    """``latest.txt`` names whatever was saved last: a periodic checkpoint under ``checkpoints/`` or a run-root
    save. Both line forms are a crash restart."""
    name = {1: P1, 2: P2}[leg] if named == "<periodic>" else named
    rec = judged(world, 5101, leg, restart=form, named=name)
    assert void_of(rec) == {}
    run = world.models / "rb_x75_b1c_s5101"
    second = starts_of(rec)[1]
    assert (second["kind"], second["launcher_shows"], second["launcher_named"], second["row_file"]) == (
        "crash", "crash", name, name)
    assert second["loaded"] == [str(run / "checkpoints" / name if named == "<periodic>" else run / name)]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("kw, why", [
    # the child loaded another file than the one the launcher named
    ({"loaded": {2: "<run>/checkpoints/checkpoint_398000150_steps.zip"}}, f"not {P2} inside the run's own dir"),
    ({"loaded": {2: f"<run>/{G.INTERRUPTED}"}}, f"not {P2} inside the run's own dir"),
    # ... or that name OUTSIDE the run's own dir, or under another of its subdirs
    ({"loaded": {2: f"<run>_other/checkpoints/{P2}"}}, f"not {P2} inside the run's own dir"),
    ({"loaded": {2: f"<models>/rb_b1c_s5101/checkpoints/{P2}"}}, f"not {P2} inside the run's own dir"),
    ({"loaded": {2: f"<run>/snapshots/{P2}"}}, f"not {P2} inside the run's own dir"),
    ({"loaded": {2: None}}, "start 2 (pid 5202, crash) printed 0"),
    # the row names another file than the launcher's line
    ({"mutate": _row(2, file="checkpoint_398000150_steps.zip")},
     f"the row names checkpoint_398000150_steps.zip, not the file the launcher's line names ({P2})"),
    ({"mutate": _row(2, file=G.INTERRUPTED)}, f"not the file the launcher's line names ({P2})"),
    # the row calls it an interval restart
    ({"mutate": _row(2, kind="interval")}, "start 2 (pid 5202, interval): the launcher log shows this start as crash"),
])
def test_a_crash_restart_from_another_file_is_void(world, form, kw, why):
    only_starts(judged(world, 5101, 2, restart=form, **kw), why)


def test_a_crash_restarts_row_may_hold_the_path(world):
    assert void_of(judged(world, 5101, 2, restart="crash", mutate=_row(2, file=f"<run>/checkpoints/{P2}"))) == {}


# ------------------------------------------------------------------------- the starts: the kind the launcher shows
@pytest.mark.parametrize("kw, why", [
    ({"mutate": _row(1, kind="interval")}, "start 1 (pid 5201, interval): the launcher log shows this start as launch"),
    ({"mutate": _row(1, kind="crash")}, "the launcher log shows this start as launch"),
    ({"mutate": _row(2, kind="launch")}, "start 2 (pid 5202, launch): the launcher log shows this start as interval"),
    ({"mutate": _row(2, kind="crash")}, "start 2 (pid 5202, crash): the launcher log shows this start as interval"),
    # a kind the registration does not have
    ({"mutate": _row(2, kind="restart")}, "not <epoch> <pid> <launch|interval|crash> <file> <offset>"),
    # two child starts with no restart line between them
    ({"between": []}, "the launcher log holds no restart line between the start before it and this one"),
    # the 24-hour interval's line is not THIS leg's interval line: the start is a crash restart to the reader
    ({"between": interval_restart(minutes=1440.0)}, "the launcher log shows this start as crash"),
    # a restart line before the launch's own start
    ({"mutate": _replace("log", "✅ Child PID 5201 started",
                         "✅ Restarting from final_model.zip\n[06:26:49] ✅ Child PID 5201 started")},
     "start 1 (pid 5201, launch): a restart line stands before the launch's first child start"),
    ({"mutate": _replace("log", "✅ Child PID 5201 started", "\n".join(
        interval_restart()[1:2] + ["[06:26:49] ✅ Child PID 5201 started"]))},
     "a restart line stands before the launch's first child start"),
])
def test_a_row_whose_kind_the_launcher_log_does_not_show_is_void(world, kw, why):
    only_starts(judged(world, 5101, 2, **kw), why)


def test_the_launchers_starts_are_read_in_its_real_line_order():
    text = "\n".join(["[07:54:42] 🚀 Starting — restart every 6.0h", "[07:54:42] ✅ Child PID 11 started",
                      *interval_restart(), "[13:59:42] ✅ Child PID 12 started", *crash_restart("checkpoint_5_steps.zip"),
                      "[17:17:01] ✅ Child PID 13 started",
                      "[18:00:00] ⏳ 6.0h elapsed — waiting for child to reach rollout boundary…",
                      "[18:20:00] ⏰ Child overran by 20m past deadline — forcing restart",
                      "[18:20:01] ✅ Restarting from checkpoint_6_steps.zip", "[18:20:01] ✅ Child PID 14 started",
                      "[19:00:00] ✅ Child PID 15 started",
                      # an interval that elapsed, then the save CRASHED: both lines stand before the start
                      "[20:00:00] ♻️  Restart interval (360.0m) elapsed — restarting at rollout boundary",
                      *crash_restart("checkpoint_7_steps.zip"), "[20:00:01] ✅ Child PID 16 started"])
    got = G.launcher_starts(text, 6)
    assert [(s.pid, s.interval, s.restarting, s.crash, s.named) for s in got] == [
        (11, False, (), (), None),
        (12, True, ("final_model_interrupted.zip",), (), "final_model_interrupted.zip"),
        (13, False, (), ("checkpoint_5_steps.zip",), "checkpoint_5_steps.zip"),
        (14, False, ("checkpoint_6_steps.zip",), (), "checkpoint_6_steps.zip"),       # the waiting line is no interval line
        (15, False, (), (), None),
        (16, True, (), ("checkpoint_7_steps.zip",), "checkpoint_7_steps.zip")]
    # the interval line is the leg's own interval, to the tenth of a minute
    assert [s.interval for s in G.launcher_starts(text, 24)] == [False] * 6
    assert G.launcher_starts("no start at all\n", 6) == []


# ------------------------------------------------------------------------ the starts: the rows and their OFFSETs
@pytest.mark.parametrize("edit, why", [
    (lambda rows: rows[:1], "the starts file holds 1 row(s) (pids [5201]); the launcher log shows 2 'Child PID N "
                            "started' line(s) (pids [5201, 5202])"),
    (lambda rows: rows + rows[1:], "the starts file holds 3 row(s) (pids [5201, 5202, 5202])"),
    (lambda rows: [], "the starts file holds 0 row(s) (pids [])"),
    (lambda rows: rows[::-1], "the starts file holds 2 row(s) (pids [5202, 5201])"),
    (lambda rows: [rows[0], [*rows[1][:1], "5299", *rows[1][2:]]], "(pids [5201, 5299])"),
    # a row that is not the five registered columns cannot be read: VOID, never a pass
    (lambda rows: [rows[0], rows[1][:4]], "row 2: not <epoch> <pid> <launch|interval|crash> <file> <offset>"),
    (lambda rows: [rows[0], [" ".join(rows[1])]], "row 2: not <epoch> <pid>"),
    (lambda rows: [rows[0], [*rows[1], "extra"]], "row 2: not <epoch> <pid>"),
    (lambda rows: [[rows[0][0], "pid", *rows[0][2:]], rows[1]], "row 1: invalid literal for int()"),
    (lambda rows: [rows[0], [*rows[1][:4], "-1"]], "row 2: a negative offset"),
    (lambda rows: [rows[0], [*rows[1][:4], "1.5"]], "row 2: invalid literal for int()"),
    (lambda rows: [rows[0], [*rows[1][:3], " ", rows[1][4]]], "row 2: not <epoch> <pid>"),
])
def test_rows_that_are_not_the_launchers_starts_pid_for_pid_are_void(world, edit, why):
    only_starts(judged(world, 5101, 2, mutate=_rows(edit)), why)


def test_blank_lines_in_the_starts_file_are_not_rows(world):
    leg = make_leg(world, spec_of(world, 5101, 2))
    leg.starts.write_text("\n" + leg.starts.read_text().replace("\n", "\n\n"))
    assert void_of(leg.judge()) == {}
    rows = G.read_starts(leg.starts)
    assert [(r.pid, r.kind, r.file) for r in rows] == [
        (5201, "launch", str(leg.run / "final_model.zip")), (5202, "interval", "final_model_interrupted.zip")]
    assert rows[0].epoch == float(EPOCH) and all(isinstance(r.offset, int) for r in rows)


def test_an_offset_must_lie_inside_its_pids_block_of_the_child_log(world):
    """Row 1's OFFSET is the child log's size BEFORE the launch (the newline in front of the marker line); a
    restart row's is the size when the chain saw the start, inside that pid's block. The four boundaries, exact."""
    leg = make_leg(world, spec_of(world, 5101, 2))
    (b1, e1), (b2, e2) = block_of(leg.run, 5201), block_of(leg.run, 5202)
    size = (leg.run / "launcher_child.full.log").stat().st_size
    rows = read_rows(leg.starts)
    assert b1 > 1 and e1 == b2 and e2 == size                       # leg 1's blocks stand before leg 2's
    assert int(rows[0][4]) == b1 - 1 and b2 < int(rows[1][4]) < e2  # what the chain writes
    for n, offset, ok in ((1, b1 - 1, True), (1, b1 - 2, False), (1, e1, True), (1, e1 + 1, False),
                          (2, b2 - 1, True), (2, b2 - 2, False), (2, size, True), (2, size + 1, False),
                          (1, 0, False), (2, int(rows[0][4]), False)):
        _row(n, offset=offset)(leg)
        probs, _facts = G.starts(leg.spec, G.Launch(leg.spec, leg.log, 0, leg.dry, leg.starts))
        pid = (5201, 5202)[n - 1]
        assert probs == ([] if ok else [
            f"start {n} (pid {pid}, {rows[n - 1][2]}): its OFFSET {offset} is outside pid {pid}'s block of "
            f"launcher_child.full.log (bytes {(b1, b2)[n - 1]}..{(e1, e2)[n - 1]}): the row is not this start's"])
        write_rows(leg.starts, rows)
    # ... and through the whole record: one row outside its block is a VOID of ``starts`` alone
    _row(2, offset=size + 1)(leg)
    only_starts(leg.judge(), f"start 2 (pid 5202, interval): its OFFSET {size + 1} is outside pid 5202's block")
    # leg 1's first start: the log did not exist, the OFFSET is 0
    one = make_leg(world, spec_of(world, 5102, 1))
    assert read_rows(one.starts)[0][4] == "0" and block_of(one.run, 4101)[0] == 1 and void_of(one.judge()) == {}


# ------------------------------------------------------------- the starts: §16.6 item 2, after EVERY start's block
@pytest.mark.parametrize("leg, kw, why", [
    # the row is missing from ONE start's block
    (1, {"ent": {1: None}}, "start 1 (pid 4101, launch): the hyperparameter table's ent_coef row(s) read none (0 "
                            "exactly '|    ent_coef   | 0.0125   |'), not that row only"),
    (2, {"ent": {1: None}}, "start 1 (pid 5201, launch): the hyperparameter table's ent_coef row(s) read none"),
    (1, {"ent": {2: None}}, "start 2 (pid 4102, interval): the hyperparameter table's ent_coef row(s) read none"),
    (2, {"ent": {2: None}}, "start 2 (pid 5202, interval): the hyperparameter table's ent_coef row(s) read none"),
    (2, {"restart": "crash", "ent": {2: None}}, "start 2 (pid 5202, crash): the hyperparameter table's ent_coef"),
    # a row at another value, alone or beside the registered one
    (1, {"ent": {2: "0.05"}}, "read ['0.05'] (0 exactly"),
    (2, {"ent": {2: "0"}}, "read ['0'] (0 exactly"),
    (2, {"child_extra": {2: ["|    ent_coef   | 0        |"]}}, "read ['0', '0.0125'] (1 exactly"),
    # the value in another line form is not the registered line
    (2, {"ent": {1: "| ent_coef   | 0.0125 |"}}, "read ['0.0125'] (0 exactly"),
])
def test_a_start_without_the_registered_ent_coef_row_is_void(world, leg, kw, why):
    only_starts(judged(world, 5101, leg, **kw), why)


@pytest.mark.parametrize("leg", [1, 2])
@pytest.mark.parametrize("kw", [
    {"mutate": _append("log", MAGNET)},                         # the banner is the LAUNCHER's event line
    {"child_extra": {1: [MAGNET.split("] ", 1)[1]]}},           # ... and is refused in the child's output too
    {"child_extra": {2: [MAGNET.split("] ", 1)[1]]}},
    {"mutate": _append("child", "[MAGNET] --magnet-kl-coef 0.05")},
    {"child_extra": {1: [VERSION_FATAL]}},
    {"child_extra": {2: [VERSION_FATAL]}},
    {"mutate": _append("log", "[06:27:20] " + VERSION_FATAL)},
])
def test_a_magnet_banner_or_a_model_version_fatal_in_either_log_is_void(world, leg, kw):
    rec = judged(world, 5101, leg, **kw)
    only_starts(rec, "a '[MAGNET] --magnet-kl-coef' or '[ModelVersion] FATAL' line in this launch (1)")
    assert by_guard(rec)["starts"]["banned_lines"] == 1


def test_leg_1s_first_start_must_seed_the_learner_at_the_parents_step(world):
    """§16.6 item 3's third record. The seed is the lineage's and the step the parent's, with commas."""
    for learner, ok in (((5101, 300_029_001), True), ((5102, 300_029_001), False), ((5101, 300_029_002), False),
                        ((5101, 300_000_000), False), (False, False)):
        rec = judged(world, 5101, 1, learner=learner)
        assert (rec["void_guards"] == []) is ok, (learner, void_of(rec))
        if not ok:
            only_starts(rec, "start 1 (pid 4101, launch): no '[LearnerSeed] --seed 5101:' line holding 'for the "
                             "segment at step 300,029,001'")
    # leg 2 is a restart: the line is not read
    assert void_of(judged(world, 5101, 2, learner=False)) == {}


# ---------------------------------------------------------------- the starts: finding this launch in the child log
def test_a_launch_is_found_by_its_pids_after_a_later_launch_and_across_a_rotation(world):
    """The child log is appended across legs and rotates (``.1`` is the NEWEST rotation). Leg 1's launch is still
    readable after leg 2 appended, a fault in leg 1's blocks is not leg 2's, and a block is found in a rotation."""
    two = make_leg(world, spec_of(world, 5101, 2))
    run = two.run
    one_spec = spec_of(world, 5101, 1)
    one = Leg(one_spec, world.job / "rb_x75_b1c_s5101_to350M.launcher.log",
              world.job / "rb_x75_b1c_s5101_to350M.dryrun.txt", world.job / "rb_x75_b1c_s5101_to350M.starts.tsv")
    for leg in (one, two):
        probs, facts = G.starts(leg.spec, G.Launch(leg.spec, leg.log, 0, leg.dry, leg.starts))
        assert probs == [] and [s["pid"] for s in facts["starts"]] == list(PIDS[leg.spec.leg])
    # a banned line and a wrong ent_coef row in LEG 1's blocks are leg 1's fault only
    live = run / "launcher_child.full.log"
    data = live.read_bytes()
    row = G.CTL_ROW.encode()
    assert data.count(row) == 4
    live.write_bytes(data.replace(row, b"|    ent_coef   | 0.05     |", 1))        # the same length: no OFFSET moves
    assert void_of(two.judge()) == {}
    probs, _facts = G.starts(one.spec, G.Launch(one.spec, one.log, 0, one.dry, one.starts))
    assert len(probs) == 1 and "start 1 (pid 4101, launch): the hyperparameter table's ent_coef row(s)" in probs[0]
    live.write_bytes(data)
    # rotate: leg 1 and leg 2's first start in .1, leg 2's second start alone in the live file
    b2, _e2 = block_of(run, 5202)
    (run / "launcher_child.full.log.1").write_bytes(data[:b2 - 1])
    live.write_bytes(data[b2 - 1:])
    assert [p.name for p in G.child_logs(run)] == ["launcher_child.full.log.1", "launcher_child.full.log"]
    rows = read_rows(two.starts)
    write_rows(two.starts, [rows[0], [*rows[1][:4], str(int(rows[1][4]) - (b2 - 1))]])      # the new file's bytes
    rec = two.judge()
    assert void_of(rec) == {}
    assert [s["block"][0] for s in starts_of(rec)] == ["launcher_child.full.log.1", "launcher_child.full.log"]
    # an older rotation still, in falling number
    (run / "launcher_child.full.log.2").write_bytes(b"\n===== child attached 2026-12-01 00:00:00 (pid 1) =====\n")
    assert [p.name for p in G.child_logs(run)] == ["launcher_child.full.log.2", "launcher_child.full.log.1",
                                                   "launcher_child.full.log"]
    assert void_of(two.judge()) == {}
    # the rotation that held this launch's first start is gone: the launch cannot be read, which is a VOID
    (run / "launcher_child.full.log.1").unlink()
    bad = void_of(two.judge())
    assert set(bad) == {"starts"} and "holds no consecutive 'child attached' blocks" in bad["starts"][0]


def test_another_launchs_log_or_a_lost_child_log_voids_the_starts(world):
    # the launcher log of another launch: its pids are not the rows'
    rec = judged(world, 5101, 2, mutate=_replace("log", "Child PID 5202 started", "Child PID 5299 started"))
    only_starts(rec, "the launcher log shows 2 'Child PID N started' line(s) (pids [5201, 5299])")
    # ... and when the rows follow it, the child log holds no such blocks
    rec = judged(world, 5101, 2, mutate=_both(_replace("log", "Child PID 5202 started", "Child PID 5299 started"),
                                              _row(2, pid=5299)))
    only_starts(rec, "holds no consecutive 'child attached' blocks for this launch's 2 start(s) (pids [5201, 5299])")
    # no child log: K9(b)'s FATAL cannot be excluded either
    rec = judged(world, 5101, 1, mutate=_rm("launcher_child.full.log"))
    assert rec["void_guards"] == ["k9b", "starts"]
    assert "no launcher_child.full.log" in void_of(rec)["k9b"][0]
    # no start line at all, with rows: a mismatch; with an empty starts file: still nothing to read, never a pass
    rec = judged(world, 5101, 1, mutate=_replace("log", "Child PID", "Child P1D", every=True))
    only_starts(rec, "the launcher log shows 0 'Child PID N started' line(s) (pids [])")
    rec = judged(world, 5101, 1, mutate=_both(_replace("log", "Child PID", "Child P1D", every=True),
                                              _rows(lambda rows: [])))
    only_starts(rec, "the launcher log shows no 'Child PID N started' line: no start can be read")


# ----------------------------------------------------------------------------------------- K9(b)'s coverage, exact
class _K9b:
    def __init__(self, rows: int, fork: int) -> None:
        self.rows, self.fork = rows, fork

    def as_dict(self) -> Dict[str, Any]:
        return {"verdict": "PASS", "fork_step": self.fork, "rows_after_fork": {"judged_max": self.rows,
                                                                               "p99": self.rows + 3},
                "fires": [], "reasons": [], "overlap": False}


def test_the_coverage_bar_is_exact_integer_arithmetic(world):
    """rows x 98,304 x 10 >= 9 x (last step - fork step): the last step that still passes, and the one after it."""
    spec = spec_of(world)
    rows = 460
    edge = spec.parent_step + (rows * 98_304 * 10) // 9            # the largest covered last step
    assert rows * 98_304 * 10 >= 9 * (edge - spec.parent_step) > rows * 98_304 * 10 - 9
    for last, ok in ((edge, True), (edge + 1, False)):
        leg = make_leg(world, spec, last=last)
        (leg.run / "checkpoints" / f"checkpoint_{last}_steps.zip").write_bytes(b"ckpt")     # ``finished`` stays clean
        rec = leg.judge(k9b_reader=lambda d, r=rows: _K9b(r, spec.parent_step))
        k = by_guard(rec)["k9b"]
        assert (k["status"] == "PASS") is ok and rec["void_guards"] == ([] if ok else ["k9b"]), void_of(rec)
        assert k["judged_rows"] == rows and k["steps_since_fork"] == last - spec.parent_step
    # a reader that cut somewhere else did not judge the fork's own rows
    leg = make_leg(world, spec)
    rec = leg.judge(k9b_reader=lambda d: _K9b(600, 300_000_000))
    assert rec["void_guards"] == ["k9b"] and "cut at step 300000000" in void_of(rec)["k9b"][0]
    assert leg.judge(k9b_reader=lambda d: _K9b(600, spec.parent_step))["void"] is False


# --------------------------------------------------------------------------------- what more than one guard reads
def test_a_guard_that_cannot_be_read_is_void_never_a_pass(world):
    # no 'Last step' line: the leg is not finished, and K9(b)'s coverage has no span to cover
    rec = judged(world, 5101, 1, mutate=_replace("log", "  Last step  :", "  Lost step  :"))
    assert rec["void_guards"] == ["finished", "k9b"]
    assert "Last step None is short of the target" in void_of(rec)["finished"][0]
    assert "the coverage cannot be read" in void_of(rec)["k9b"][0]
    # no model_config.json: the lever's record cannot be read
    rec = judged(world, 5101, 1, mutate=_rm("model_config.json"))
    assert rec["void_guards"] == ["lever"] and "could not be read (GuardError" in void_of(rec)["lever"][0]
    # no metadata.json: every guard that reads it (leg 1's parent guard too), and nothing REPORTED from it
    for leg, want in ((1, ["pin", "parent", "matchup", "lever"]), (2, ["pin", "matchup", "lever"])):
        rec = judged(world, 5101, leg, mutate=_rm("metadata.json"))
        assert rec["void_guards"] == want
        assert all("could not be read (GuardError" in probs[0] for probs in void_of(rec).values())
        assert rec["reported"]["argv_differs"] is None and rec["reported"]["torch_version"] is None
    # no run dir at all: every guard is VOID
    leg = make_leg(world, spec_of(world, 5110, 1))
    shutil.rmtree(leg.run)
    rec = leg.judge()
    assert rec["void"] is True and rec["void_guards"] == list(G.GUARDS)
    assert rec["final_sha256"] is None and rec["reported"] is None
    assert all(g["problems"] == [f"no run dir {leg.run}"] for g in rec["guards"])


def test_an_argv_beyond_the_registered_one_is_reported_never_a_guard(world):
    rec = judged(world, 5101, 2, mutate=lambda leg: _edit_json(
        "metadata.json", launcher_command=json.loads((leg.run / "metadata.json").read_text())["launcher_command"]
        + " --trunk-precision fp32")(leg))
    assert rec["void"] is False
    diff = rec["reported"]["argv_differs"]
    assert diff["original_command"] is None and "--trunk-precision fp32" in diff["launcher_command"]


def test_an_absent_magnet_coefficient_is_no_lever(world):
    """§16.11 item 8: ``magnet_kl_coef`` 0.0 OR ABSENT."""
    rec = judged(world, 5101, 1, md_kl=DROP, cli_kl=DROP, kl=DROP)
    assert void_of(rec) == {}
    assert by_guard(rec)["lever"]["magnet_kl_coef"] == {"metadata.json": None, "model_config.json": None,
                                                        "cli_args": None}


# ---------------------------------------------------------------------------------------------------- the stand-in
def make_standin(world: World, run: str = "rb_x73_ctl_s7361", **kw: Any) -> Leg:
    kw.setdefault("restart", None)
    return make_leg(world, G.standin_spec(run, models_dir=world.models), **kw)


def test_a_stand_in_is_judged_under_x73s_parameters_and_says_so(world):
    """X73's unchanged fork: made from the parent's RUN DIR, seed 7361, target 320M, 24 h, no ``--log-level``."""
    leg = make_standin(world)
    spec = leg.spec
    assert (spec.run, spec.seed, spec.leg, spec.target, spec.form, spec.interval_hours, spec.log_level,
            spec.standin) == ("rb_x73_ctl_s7361", 7361, 1, 320_000_000, G.FORK, 24, None, True)
    assert spec.parent_dir == world.models / "rb_b1c_s5101" and spec.guards == G.GUARDS
    assert G.registered_argv(spec) == X73.registered_argv(7361, X73.Parent(
        1, "rb_b1c_s5101", "NOT-PLATEAUED", 300_000_000, 320_000_000, str(spec.parent_dir / "final_model.zip"),
        spec.parent_sha256, spec.parent_step, 300_000_050, "status"))
    rec = leg.judge()
    assert void_of(rec) == {} and rec["standin"] is True and rec["leg"] == 1 and rec["seed"] == 7361
    assert rec["schema"] == "x75_void_guards_v1" and [g["guard"] for g in rec["guards"]] == list(G.GUARDS)
    assert rec["parent"]["dir"] == str(world.models / "rb_b1c_s5101") and rec["target"] == 320_000_000
    assert starts_of(rec)[0]["loaded"] == [str(world.models / "rb_b1c_s5101" / "final_model.zip")]
    assert rec["reported"]["argv_differs"] == {"original_command": None, "launcher_command": None}
    shutil.rmtree(world.archive)                        # no archive copy is a stand-in's parent
    assert leg.judge()["void"] is False
    # its interval is 24 hours: that line, and not X75's 6-hour one, is its interval restart
    assert void_of(make_standin(world, "rb_x73_ctl_s7362", restart="interval").judge()) == {}
    bad = make_standin(world, "rb_x73_ctl_s7363", restart="interval", between=interval_restart(minutes=360.0)).judge()
    only_starts(bad, "the launcher log shows this start as crash")


def test_a_stand_in_is_never_an_x75_leg_and_an_x75_leg_never_a_stand_in(world):
    leg = make_standin(world)
    # X75's own fork form on the stand-in's files: the fork was made from the run dir, not the archive parent
    as_x75 = dataclasses.replace(leg.spec, standin=False, parent_dir=world.archive / "rb_b1c_s5101")
    rec = G.judge(as_x75, leg.log, 0, leg.dry, leg.starts)
    assert rec["void_guards"] == ["parent", "starts", "pool_seed", "inherit"] and rec["standin"] is False
    for bad in ("rb_x73_ctl_s7361", "rb_x73_swap_s7351", "rb_x75_b1c_s5103", "rb_b1c_s5101", "5101", ""):
        with pytest.raises(G.UsageError, match="is not an X75 fork run"):
            G.leg_spec(bad, 1, models_dir=world.models)
    for bad in ("rb_x73_swap_s7351", "rb_x75_b1c_s5101", "rb_x73_ctl_s7364", "rb_b1c_s5101"):
        with pytest.raises(G.UsageError, match="is not a stand-in"):
            G.standin_spec(bad, models_dir=world.models)
    for leg_no in (3, 0, True):
        with pytest.raises(G.UsageError, match="is not one of"):
            G.leg_spec("rb_x75_b1c_s5101", leg_no, models_dir=world.models)
    with pytest.raises(G.UsageError, match="no run archive"):
        G.leg_spec("rb_x75_b1c_s5101", 1, models_dir=world.job / "no_models")


# -------------------------------------------------------------------------------------------------------- the CLI
def cli(leg: Leg, world: World, *more: str, rc: int = 0) -> List[str]:
    head = ["standin", "--run", leg.spec.run] if leg.spec.standin else ["leg", "--run", leg.spec.run, "--leg",
                                                                        str(leg.spec.leg)]
    return [*head, "--launcher-log", str(leg.log), "--rc", str(rc), "--dry-run", str(leg.dry), "--starts",
            str(leg.starts), "--models-dir", str(world.models), *more]


def test_the_cli_exits_by_the_verdict_and_writes_the_record(world, capsys, monkeypatch):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(world.archive.parent.parent))
    assert G.archive_parents_dir() == world.archive
    leg = make_leg(world, spec_of(world, 5102, 1))
    out = world.job / "guards" / "rb_x75_b1c_s5102_to350M.guards.json"
    assert G.main(cli(leg, world, "--out", str(out))) == G.EXIT_OK == 0          # the archive: the default, the env's
    rec = json.loads(out.read_text())
    assert rec == json.loads(capsys.readouterr().out) and rec["void"] is False and rec["standin"] is False
    assert rec["parent"]["dir"] == str(world.archive / "rb_b1c_s5102") and not list(out.parent.glob("*.tmp*"))
    # a VOID is exit 3, and the record replaces the earlier one
    assert G.main(cli(leg, world, "--out", str(out), rc=137)) == G.EXIT_VOID == 3
    assert json.loads(out.read_text())["void_guards"] == ["finished"]
    capsys.readouterr()
    assert G.main(cli(leg, world, "--archive-parents", str(world.job))) == 3     # no archive parent there
    assert json.loads(capsys.readouterr().out)["void_guards"] == ["parent", "starts", "pool_seed", "inherit"]
    assert G.main(cli(leg, world, "--archive-parents", str(world.archive))) == 0
    # the run archive: $GEN3AI_MODELS_DIR when --models-dir is not typed
    monkeypatch.setenv("GEN3AI_MODELS_DIR", str(world.models))
    assert G.main(cli(leg, world)[:-2]) == 0
    capsys.readouterr()


def test_the_clis_stdout_is_the_record_alone_when_a_reported_reader_refuses(world, capsys):
    """The entropy and ``time/fps`` readers print a refusal to stdout when the lineage record and the inherited
    prefix disagree on the fork step: the refusal goes to stderr, REPORTED says ``unread``, the guards decide."""
    leg = make_leg(world, spec_of(world, 5101, 1), fork_step=300_000_000)
    out = world.job / "refused.json"
    assert G.main(cli(leg, world, "--archive-parents", str(world.archive), "--out", str(out))) == 3
    got = capsys.readouterr()
    rec = json.loads(got.out)
    assert rec == json.loads(out.read_text()) and rec["void_guards"] == ["parent"]
    assert "REFUSING: " in got.err and "disagrees with the inherited TensorBoard prefix" in got.err
    assert rec["reported"]["entropy_last20"].startswith("unread (")
    assert rec["reported"]["fps"].startswith("unread (SystemExit: 2)")
    assert rec["reported"]["lr_last"] == 1.0e-4                          # what could be read still is


def test_the_cli_runs_the_registrations_own_command_line(world, capsys):
    """PREREG §16.9 step 2, token for token, with the chain's file names."""
    text = " ".join(repo_path(G.PREREG).read_text(encoding="utf-8").split())
    line = re.search(r"`python -m main\.x75\.guards (leg --run <fork run> [^`]+)`", text).group(1)
    make_leg(world, spec_of(world, 5110, 2))
    stem = str(world.job / "rb_x75_b1c_s5110_to400M")           # the files ``make_leg`` wrote, by §16.1's names
    argv = line.replace("<fork run>", "rb_x75_b1c_s5110").replace("<1 or 2>", "2").replace("<leg>", stem).split()
    assert [a for a in argv if a.startswith("--")] == ["--run", "--leg", "--launcher-log", "--rc", "--dry-run",
                                                       "--starts", "--out"]
    assert G.main([*argv, "--models-dir", str(world.models), "--archive-parents", str(world.archive)]) == 0
    rec = json.loads(Path(stem + ".guards.json").read_text())
    assert rec == json.loads(capsys.readouterr().out)
    assert (rec["run"], rec["leg"], rec["void"], rec["inputs"]["launcher_rc"]) == ("rb_x75_b1c_s5110", 2, False, 0)


def test_the_cli_refuses_a_usage_error_with_exit_2(world, capsys):
    leg = make_leg(world, spec_of(world, 5102, 2), restart=None)
    assert G.main(cli(leg, world, "--archive-parents", str(world.archive))) == 0
    capsys.readouterr()
    # a missing chain record is a usage error, never a pass and never a VOID
    for flag in ("--launcher-log", "--dry-run", "--starts"):
        argv = cli(leg, world)
        argv[argv.index(flag) + 1] = str(world.job / "none")
        assert G.main(argv) == G.EXIT_USAGE == 2
        assert f"USAGE: {flag} {world.job / 'none'}: no such file" in capsys.readouterr().err
    # `leg` refuses an X73 run, `standin` an X75 run; an unknown leg; no run archive
    swap = lambda argv, flag, value: [value if i and argv[i - 1] == flag else a for i, a in enumerate(argv)]  # noqa: E731
    assert G.main(swap(cli(leg, world), "--run", "rb_x73_ctl_s7362")) == 2
    assert "is not an X75 fork run" in (err := capsys.readouterr().err) and "a stand-in is read by `standin`" in err
    assert G.main(["standin", *cli(leg, world)[1:3], *cli(leg, world)[5:]]) == 2
    assert "'rb_x75_b1c_s5102' is not a stand-in" in capsys.readouterr().err
    assert G.main(swap(cli(leg, world), "--leg", "3")) == 2
    assert "leg 3 is not one of [1, 2]" in capsys.readouterr().err
    assert G.main(swap(cli(leg, world), "--models-dir", str(world.job / "no_models"))) == 2
    assert "no run archive" in capsys.readouterr().err
    # argparse's own usage errors are exit 2 too: no --starts, the stale --seed, a stand-in with --leg
    for argv in ([a for a in cli(leg, world) if a not in ("--starts", str(leg.starts))],
                 ["leg", "--seed", "5102", *cli(leg, world)[3:]],
                 ["standin", "--run", "rb_x73_ctl_s7362", "--leg", "1", *cli(leg, world)[5:]]):
        with pytest.raises(SystemExit) as exc:
            G.main(argv)
        assert exc.value.code == 2
    capsys.readouterr()


def test_the_cli_reads_a_stand_in(world, capsys):
    leg = make_standin(world, "rb_x73_ctl_s7362")
    out = world.job / "7362.json"
    assert G.main(cli(leg, world, "--out", str(out))) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec == json.loads(out.read_text())
    assert rec["standin"] is True and rec["run"] == "rb_x73_ctl_s7362" and rec["parent"]["run"] == "rb_b1c_s5102"
    assert G.main(cli(leg, world, rc=1)) == 3
    assert json.loads(capsys.readouterr().out)["standin"] is True
