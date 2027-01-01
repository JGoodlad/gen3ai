"""Going to Windows and coming back: stop training cleanly, say whether a reboot is safe, and plan the resume.

    scripts/ops/box_pause.sh check    look only: what is running, what a reboot right now would cost
    scripts/ops/box_pause.sh stop     each training run saves and exits (up to about 4 minutes), then "SAFE TO REBOOT"
    scripts/ops/box_pause.sh after    back on Linux: each stopped run, the save to resume from, the exact command
                                      (`resume-plan` is the same verb)

The owner types ``gen3ai-windows`` (a small launcher of this, in ``~/.local/bin``). It never reboots the box, never uses
root, and never starts training: a registered experiment goes on through its own driver, anything else by the printed
command. How to operate it: ``designs/ops/TRAINING_RUN_SOP.md`` "Stopping for Windows".

WHICH SAVE IS SOUND (:func:`judge_save`). The newest one is read whole: the zip's checksums, its policy and optimizer,
the step inside the zip against the step in the ``.json`` beside it (the fixed-name interrupted save is two renames, so a
power cut between them pairs new weights with the previous save's record), and whatever the run's own levers need on a
resume: the cosine's start rate, the adaptive batch's K, the magnet's weights. A crash's save counts only when
``latest.txt`` names it. An unsound one is skipped and the one before it is used, and the loss is said.

AFTER AN UNANNOUNCED REBOOT there is no marker, so :func:`candidates` also offers every run in the archive that was still
writing its launcher log when the machine went down and did not finish.
"""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from main.exit_codes import EXCEPTION_SAVE_ZIP
from main.launcher.checkpoint import (CHECKPOINTS_DIRNAME, STOP_SAVE_SLACK_S, _set_arg, _strip_value_flags,
                                      run_dir_for_checkpoint)
from utils import procfs
from utils.atomic_io import atomic_write_json
from utils.paths import repo_path, resolve_archive_ref, run_archive_dir

SCHEMA = "gen3_box_pause_v1"
LAUNCHER_MODULES = ("main.launcher", "main.launcher.tui")
TRAINER_SCRIPT = "train_rl_agent.py"
#: The launcher SIGKILLs a stuck trainer 150 s after the request (``main.launcher.run.KILL_GRACE_SECONDS``); the rest is
#: its own teardown.
STOP_S = 240.0
#: A program that starts something else when a run ends could launch the next run after a stop: look again this often.
ROUNDS = 3
SETTLE_S = 3.0
#: How far before the boot `after` looks for a cut run when the time the machine went down is unknown.
LOOKBACK_S = 3 * 86400.0
#: A live run writes its launcher log at least this often (start-up's compile is the longest silence).
QUIET_S = 1800.0
#: A scheduler of test games, asked to start no further one: how its argv ends, and its plain name.
SCHEDULERS = {"foulplay_r1/window.py": "No further Foul Play test will start."}
_ZIP_MEMBERS = {"data", "policy.pth", "policy.optimizer.pth"}


# ------------------------------------------------------------------------------------------------- processes
Table = Dict[int, List[str]]


def read_table() -> Table:
    """Every process's argv. The tests hand in a table of their own processes instead."""
    out: Table = {}
    for pid in procfs.all_pids():
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                out[pid] = [x.decode(errors="replace") for x in f.read().split(b"\0") if x]
        except OSError:
            continue
    return out


def option(argv: List[str], *names: str) -> Optional[str]:
    """The last value of any spelling of a flag (``--x v`` and ``--x=v``)."""
    got = None
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                got = argv[i + 1]
            elif a.startswith(n + "="):
                got = a[len(n) + 1:]
    return got


def is_launcher(argv: List[str]) -> bool:
    return any(a == "-m" and b in LAUNCHER_MODULES for a, b in zip(argv[:5], argv[1:6])) and "--dry-run" not in argv


def is_trainer(argv: List[str]) -> bool:
    return any(os.path.basename(a) == TRAINER_SCRIPT for a in argv[1:4]) and "python" in os.path.basename(argv[0])


def boot_time() -> float:
    with open("/proc/stat", encoding="ascii") as f:
        return float(next(ln for ln in f if ln.startswith("btime")).split()[1])


@dataclass
class Live:
    """One live training run: who to ask, every process that must be gone, and its run dir (None while it has none)."""

    ask: int
    pids: Dict[int, int]                       # pid -> start time, so a reused pid is never taken for it
    run: Optional[str]
    began_at: float = 0.0                      # wall time its training process started

    @property
    def name(self) -> str:
        return os.path.basename(self.run) if self.run else "a run that is still starting"

    def gone(self) -> bool:
        return not any(procfs.pid_alive(p) and getattr(procfs.read_stat(p), "starttime", None) == t
                       for p, t in self.pids.items())


def _run_dir(argv: List[str], models: Path) -> Optional[str]:
    run_dir, name, model = option(argv, "--run-dir"), option(argv, "--run-name", "--run_name"), option(argv, "--model")
    if run_dir:
        return os.path.abspath(run_dir)
    if name:
        return str(models / os.path.basename(name.rstrip("/")))
    return run_dir_for_checkpoint(resolve_archive_ref(model)) if model else None


def _live(ask: int, pids: Dict[int, int], run: Optional[str]) -> Live:
    return Live(ask, pids, run, began_at=boot_time() + max(pids.values()) / procfs.HZ)


def live_runs(table: Table, models: Path) -> List[Live]:
    """Every live run: a launcher with its trainer, or a trainer whose launcher is gone."""
    out, claimed = [], set()
    stats = {p: s for p in table if (s := procfs.read_stat(p)) is not None and s.state not in ("Z", "X")}
    trainers = [p for p in stats if is_trainer(table[p])]
    for pid in sorted(p for p in stats if is_launcher(table[p])):
        kids = [t for t in trainers if pid in procfs.ancestors(t, stats)]
        claimed.update(kids)
        run = next((r for a in [*(table[k] for k in kids), table[pid]] if (r := _run_dir(a, models))), None)
        out.append(_live(pid, {p: stats[p].starttime for p in (pid, *kids)}, run))
    for pid in sorted(set(trainers) - claimed):
        if not any(t in procfs.ancestors(pid, stats) for t in trainers):          # a trainer's own worker is not a run
            out.append(_live(pid, {pid: stats[pid].starttime}, _run_dir(table[pid], models)))
    return out


def other_work(table: Table) -> List[Dict[str, Any]]:
    """Tests in progress, by plain name. A reboot loses only the piece each is on."""
    out = []
    for pid, a in sorted(table.items()):
        module = next((b for x, b in zip(a[:5], a[1:6]) if x == "-m"), "")
        if module == "main.anchors":
            out.append({"pid": pid, "what": "a test against an outside program", "unit": next((x for x in a if "/units/" in x), "")})
        elif module in ("main.h2h", "main.refcal.cross"):
            out.append({"pid": pid, "what": "a match test on the graphics card", "unit": ""})
        elif a and a[0].endswith("bash") and any(x.endswith("ship_gate.sh") for x in a[1:3]):
            out.append({"pid": pid, "what": "a code check", "unit": ""})
    return out


# ------------------------------------------------------------------------------------------------------ saves
@dataclass
class Save:
    """One save of a run, judged. ``problems`` empty = a resume may start from it."""

    zip: str
    step: int = 0
    saved_at: float = 0.0
    lr: Optional[float] = None
    handoff_lr: Optional[float] = None
    problems: List[str] = field(default_factory=list)


def _json(path: "str | os.PathLike[str]") -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _zip_problem(path: str, members: "set[str]") -> Optional[str]:
    """Reads every byte (the zip's own checksums). None = whole."""
    name = os.path.basename(path)
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad or not members <= set(z.namelist()):
                return f"{name} is damaged"
    except FileNotFoundError:
        return f"{name} is missing"
    except (OSError, zipfile.BadZipFile, EOFError, RuntimeError, ValueError) as e:
        return f"{name} is damaged ({type(e).__name__})"
    return None


def judge_save(zip_path: str, levers: Dict[str, Any]) -> Save:
    """``zip_path`` against the module docstring's rule; ``levers`` is the run's recorded ``cli_args``."""
    stem = os.path.splitext(zip_path)[0]
    side = _json(stem + ".json")
    s = Save(zip_path, lr=side.get("lr"), handoff_lr=side.get("handoff_lr"))
    with contextlib.suppress(OSError):
        s.saved_at = os.path.getmtime(zip_path)
    if (bad := _zip_problem(zip_path, _ZIP_MEMBERS)):
        s.problems.append(bad)
        return s
    try:
        with zipfile.ZipFile(zip_path) as z:
            s.step = int(json.loads(z.read("data"))["num_timesteps"])
    except (KeyError, TypeError, ValueError):
        s.problems.append(f"{os.path.basename(zip_path)} does not say which step it is")
    if not side:
        s.problems.append("the record beside it (.json) is missing or unreadable")
    elif side.get("num_timesteps") is not None and int(side["num_timesteps"]) != s.step:
        s.problems.append(f"the record beside it is another save's (step {int(side['num_timesteps']):,}, not {s.step:,})")
    start = levers.get("anneal_lr_start_steps")
    if start is not None and s.step >= int(start) and not s.handoff_lr:
        s.problems.append("it lost its learning-rate schedule")
    if levers.get("adaptive_batch") not in (None, "off") and not side.get("grad_accum_steps"):
        s.problems.append("it lost its batch size")
    if float(levers.get("magnet_kl_coef") or 0) > 0 and (bad := _zip_problem(stem + ".magnet.pt", set())):
        s.problems.append(bad)
    return s


def _levers(run: str) -> Dict[str, Any]:
    meta = _json(os.path.join(run, "metadata.json"))
    out = dict(meta.get("cli_args") or {})
    for k in ("magnet_kl_coef",):                       # an untyped fork lever lives in the resolved record
        out[k] = out.get(k) or meta.get(k)
    return out


def saves(run: str) -> List[str]:
    """Every save a resume may use, newest first. ``final_model.zip`` is the finished run's, not one of them."""
    root = Path(run)
    pointed = None
    with contextlib.suppress(OSError):
        pointed = (root / "latest.txt").read_text().strip()
    found = {str(p) for p in (root / CHECKPOINTS_DIRNAME).glob("checkpoint_*.zip")}
    found |= {str(p) for p in (root / "final_model_interrupted.zip", root / EXCEPTION_SAVE_ZIP)
              if p.exists() and (p.name != EXCEPTION_SAVE_ZIP or pointed == EXCEPTION_SAVE_ZIP)}
    return sorted(found, key=lambda p: (os.path.getmtime(p), p), reverse=True)


def best_save(run: str) -> Tuple[Optional[Save], List[Save]]:
    """``(the newest sound save, the newer ones that are not sound)``."""
    levers, bad = _levers(run), []
    for z in saves(run):
        s = judge_save(z, levers)
        if not s.problems:
            return s, bad
        bad.append(s)
    return None, bad


def finished(run: str) -> bool:
    final = os.path.join(run, "final_model.zip")
    target = _levers(run).get("steps")
    if not os.path.exists(final) or target is None:
        return False
    return judge_save(final, {}).step >= int(target)


def _mins(seconds: float) -> str:
    m = max(0, round(seconds / 60))
    return "less than a minute" if m < 1 else f"{m} minute{'' if m == 1 else 's'}" if m < 120 else f"{m / 60:.1f} hours"


def _save_text(s: Save) -> str:
    return f"complete save at step {s.step / 1e6:.2f}M"


# ------------------------------------------------------------------------------------------- the three verbs
def down_time() -> Optional[float]:
    """When the machine went down before this boot: the last entry of the previous boot's journal (None = unknown).
    The boot time cannot stand in for it: the time in between may have been spent in Windows."""
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        res = subprocess.run(["journalctl", "--list-boots", "--no-pager", "-o", "json"], capture_output=True, text=True, timeout=20)
        return float(next(b["last_entry"] for b in json.loads(res.stdout) if b["index"] == -1)) / 1e6
    return None


@dataclass
class Box:
    """Where things are, and the test seams."""

    models: Path
    marker: Path
    table: Callable[[], Table] = read_table
    say: Callable[[str], None] = lambda s: print(s, flush=True)
    stop_s: float = STOP_S
    settle_s: float = SETTLE_S
    down: Callable[[], Optional[float]] = down_time

    @classmethod
    def here(cls) -> "Box":
        return cls(run_archive_dir(), Path(os.environ.get("GEN3AI_BOX_PAUSE_FILE")
                                           or Path.home() / ".local/state/gen3ai/box_pause.json"))


def check(box: Box) -> bool:
    table = box.table()
    runs, ok = live_runs(table, box.models), True
    if not runs:
        box.say("No training is running.")
    for r in runs:
        if r.run is None or not saves(r.run):
            box.say(f"Training. {r.name}: no save yet; it is still in its first minutes, and a reboot loses those.")
            continue
        s, bad = best_save(r.run)
        for b in bad:
            box.say(f"  {os.path.basename(b.zip)} cannot be used: {'; '.join(b.problems)}.")
        if s is None:
            ok = False
            box.say(f"PROBLEM. {r.name}: none of its saves can be used.")
        else:
            box.say(f"Training. {r.name}: {_save_text(s)}. A reboot right now loses "
                    f"{_mins(time.time() - max(s.saved_at, r.began_at))} of training; 'stop' first loses at most a minute or two.")
    for w in other_work(table):
        box.say(f"Also running: {w['what']}. A reboot loses that piece; it is played again.")
    return ok


def _ask(box: Box, runs: List[Live]) -> float:
    t0 = time.time()
    for r in runs:
        box.say(f"Asking {r.name} to save and stop (up to {box.stop_s / 60:.0f} minutes)...")
        with contextlib.suppress(ProcessLookupError):
            os.kill(r.ask, signal.SIGTERM)
    while time.time() - t0 < box.stop_s and not all(r.gone() for r in runs):
        time.sleep(0.5)
    return t0


def _stopped(box: Box, r: Live, t0: float) -> Dict[str, Any]:
    """What one asked run left, said and recorded."""
    gone = r.gone()
    row: Dict[str, Any] = {"run": r.run, "stopped": gone, "sound": True, "saved_on_stop": False}
    s, bad = best_save(r.run) if r.run else (None, [])
    for b in bad:
        box.say(f"  {os.path.basename(b.zip)} cannot be used: {'; '.join(b.problems)}.")
    if s is None:
        row["sound"] = not bad
        box.say(f"  PROBLEM. {r.name}: none of its saves can be used." if bad else
                f"  {r.name} had no save yet, so there is nothing to lose but its first minutes. It starts again from the beginning.")
        return row
    fresh = s.saved_at >= t0 - STOP_SAVE_SLACK_S
    row.update(saved_on_stop=fresh, zip=s.zip, step=s.step, saved_at=time.strftime("%F %T", time.localtime(s.saved_at)),
               handoff_lr=s.handoff_lr, lr=s.lr)
    lost = "" if fresh else f", {_mins(t0 - max(s.saved_at, r.began_at))} before the stop; that part is trained again"
    box.say(f"  {r.name}: {_save_text(s)}{lost}.")
    if not gone:
        box.say("  It has not stopped yet. The save above is good all the same, so a reboot is fine.")
    return row


def stop(box: Box) -> bool:
    done: Dict[str, Any] = {"schema": SCHEMA, "at": time.strftime("%F %T"), "why": "owner is going to Windows", "runs": [],
                            "tests": [], "safe": False, "finished": False}
    box.marker.parent.mkdir(parents=True, exist_ok=True)
    table = box.table()
    for pid, a in table.items():
        for tail, said in SCHEDULERS.items():
            if "python" in os.path.basename(a[0] if a else "") and any(x.endswith(tail) for x in a[1:4]):
                done["foulplay_window"] = {"pid": pid, "argv": a}
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
                box.say(said)
    ok = True
    asked: Set[int] = set()
    for _ in range(ROUNDS):
        runs = [r for r in live_runs(table, box.models) if r.ask not in asked]
        if not runs:
            break
        if asked:
            box.say("Something started another training run after the stop; stopping that one too.")
        asked |= {r.ask for r in runs}
        done["runs"] += [{"run": r.run, "asked": True} for r in runs]
        atomic_write_json(box.marker, done, indent=1)       # a reboot in the middle of a stop still finds what was running
        t0 = _ask(box, runs)
        rows = [_stopped(box, r, t0) for r in runs]
        done["runs"][-len(runs):] = rows
        ok &= all(row["sound"] for row in rows)
        time.sleep(box.settle_s)
        table = box.table()
    else:
        if [r for r in live_runs(table, box.models) if r.ask not in asked]:
            ok = False
            box.say("PROBLEM. Something keeps starting new training runs.")
    if not asked:
        box.say("No training is running.")
    done["tests"] = other_work(table)
    for w in done["tests"]:
        box.say(f"Still running: {w['what']}. A reboot loses that piece; it is played again.")
    done.update(safe=ok, finished=True)
    atomic_write_json(box.marker, done, indent=1)
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(["sync"], check=False, timeout=60)
    box.say("\nSAFE TO REBOOT." if ok else "\nNOT SAFE YET: see PROBLEM above, and ask the orchestrator first.")
    return ok


# ------------------------------------------------------------------------------------------------ coming back
def last_sign(run: str) -> float:
    """The last write a live run is sure to have made: its launcher log, else its newest save or record."""
    out = 0.0
    for name in ("launcher_child.log", "metadata.json", "latest.txt"):
        with contextlib.suppress(OSError):
            out = max(out, os.path.getmtime(os.path.join(run, name)))
    return out


def _resumed_at(run: str) -> float:
    """When the run's last training process started, from its launcher log (0 when the line has rotated out)."""
    out = 0.0
    with contextlib.suppress(OSError, ValueError):
        for ln in Path(run, "launcher_child.log").read_text(errors="replace").splitlines():
            if ln.startswith("===== child attached "):
                out = time.mktime(time.strptime(ln[21:40], "%Y-%m-%d %H:%M:%S"))
    return out


def candidates(models: Path, boot: float, down: Optional[float]) -> List[str]:
    """Runs that were alive when the machine went down and did not finish, the latest first. Without ``down`` the
    window is :data:`LOOKBACK_S` before ``boot``, which also offers a run that was stopped on purpose in it."""
    since = boot - LOOKBACK_S if down is None else down - QUIET_S
    until = boot if down is None else max(boot, down + QUIET_S)      # Windows can leave the clock hours early until it syncs
    found = []
    with os.scandir(models) as it:
        for d in it:
            if d.is_dir() and since <= last_sign(d.path) <= until and os.path.exists(
                    os.path.join(d.path, "launcher_child.log")) and not finished(d.path):
                found.append(d.path)
    return sorted(found, key=last_sign, reverse=True)


def resume_command(run: str, save: str) -> Tuple[List[str], List[str]]:
    """``(the launcher's arguments, warnings)``: the run's last launch command in the launcher's own restart form
    (`checkpoint.resume_child_args`'s two edits), held to the commit the run was trained on."""
    from main.checkargs import strip_program_token
    from main.train.combination_checks import fresh_only_flags

    meta, warn = _json(os.path.join(run, "metadata.json")), []
    command = meta.get("launcher_command")
    if not command:
        warn.append("this run was not started through the launcher; the command below starts it through the launcher")
        command = meta.get("original_command") or ""
    args = strip_program_token(shlex.split(command))
    args, _dropped = _strip_value_flags(args, fresh_only_flags())
    args = _set_arg(args, "--model", save)
    sha = str(meta.get("git_hash") or "")
    if len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
        args, _dropped = _strip_value_flags(args, ("--pin-to-hash",))
        args = [a for a in args if a not in ("--no-pin", "--sync-to-main")]
        args = _set_arg(args, "--pin-commit", sha)
    else:
        warn.append(f"the run's commit is not on record ({sha or 'none'}): check which code it must resume on")
    return args, warn


def registrations(run_name: str, root: Optional[Path] = None) -> List[str]:
    """The registered experiments whose launch files name this run, and any resume script that names one of them."""
    root = root or repo_path("designs", "research_state", "measurements")
    if not root.is_dir():
        return []
    own = sorted({p.parent for p in root.glob("*/argv*.txt") if run_name in p.read_text(errors="replace").split()})
    later = [p for p in sorted(root.glob("*/resume*.sh")) if any(d.name in p.read_text(errors="replace") for d in own)]
    return [str(p) for p in (*own, *later)]


def after(box: Box, boot: Optional[float] = None) -> bool:
    """Say what was running before the boot and how each run goes on. Starts nothing."""
    boot = boot_time() if boot is None else boot
    marker = _json(box.marker)
    live = {r.run for r in live_runs(box.table(), box.models)}
    marked = list(dict.fromkeys(str(r["run"]) for r in marker.get("runs") or [] if r.get("run")))
    if marker:
        when = f"The stop of {marker.get('at')}"
        cut = "" if marker.get("finished", True) else " It was cut off before it finished."
        box.say(f"{when} recorded {len(marked)} training run(s).{cut}")
    else:
        box.say("No stop was recorded before this boot; looking for runs that were cut off.")
    box.say(f"The machine started at {time.strftime('%F %T', time.localtime(boot))}.")
    ok, runs = True, marked + [r for r in candidates(box.models, boot, box.down()) if r not in marked]
    if not runs:
        box.say("No training run was interrupted.")
    for run in runs:
        name = os.path.basename(run)
        if run in live:
            box.say(f"\n{name}: running again.")
            continue
        if not os.path.isdir(run):
            box.say(f"\n{name}: its folder is gone; it had not saved anything, or it was moved.")
            continue
        if finished(run):
            box.say(f"\n{name}: finished.")
            continue
        end, (s, bad) = last_sign(run), best_save(run)
        box.say(f"\n{name}: stopped before its end; last sign of life {time.strftime('%F %T', time.localtime(end))}.")
        for b in bad:
            box.say(f"  not usable: {b.zip}: {'; '.join(b.problems)}")
        if s is None:
            ok &= not bad
            box.say("  PROBLEM: none of its saves can be used." if bad else "  It had no save yet: start it again from the beginning.")
            continue
        gap = max(0.0, end - max(s.saved_at, _resumed_at(run)))
        box.say(f"  SOUND save: {s.zip} (step {s.step:,}); training lost: "
                + (f"about {_mins(gap)}, trained again" if gap > 60 else "a minute or two at most"))
        for p in registrations(name):
            box.say(f"  A REGISTERED EXPERIMENT: {p}")
        if registrations(name):
            box.say("  Resume it through that experiment's own driver or resume script, not by the command below.")
        args, warn = resume_command(run, s.zip)
        for w in warn:
            box.say(f"  WARNING: {w}")
        box.say("  The command (add --dry-run to check it first; it needs the GPU lease and a nice-0 shell in the main checkout):")
        box.say(f"  python -m main.launcher {shlex.join(args)}")
    return ok


VERBS = {"check": check, "stop": stop, "after": after, "resume-plan": after}


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in VERBS:
        print((__doc__ or "").split("\n\n")[0] + "\n\n" + (__doc__ or "").split("\n\n")[1])
        return 2
    return 0 if VERBS[argv[0]](Box.here()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
