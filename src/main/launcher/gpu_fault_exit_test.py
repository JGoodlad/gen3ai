"""The launcher's GPU-FAULT guard (`main/launcher/gpu_fault_gate.py`): loud, fast, never blocking.

THE INCIDENT (2026-11-28): the card's GSP died, the child wrote an exception save off it for 28 min, then hung in the
driver's teardown; the launcher waited in `wait()` for ever and nothing alerted. Pinned here, each failing on revert:

* a child exit the probe calls FAULT is NOT restarted: exit `LAUNCHER_GPU_FAULT` (10), the marker written;
* the periodic probe SIGKILLs a still-running child on a FAULT (no SIGTERM: no save off a faulted card);
* a child alive past the reap bound after its SIGKILL ends the session (10 on a fault, else 11) and is left behind;
* the preflight refuses a CUDA launch (exit 10, nothing created) on a FAULT or a standing marker, never on UNKNOWN,
  and `--dry-run` prints the same verdict.

No test reads this box's GPU or kernel log: every probe is injected (the default one is sealed under pytest).
"""
import io
import queue
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

import main.launcher.dry_run as dry_run_mod
import main.launcher.gpu_fault_gate as gate
from main.exit_codes import LAUNCHER_CHILD_UNREAPABLE, LAUNCHER_GPU_FAULT, TrainExitCode
from main.launcher.run import _SessionCtx, _supervise
from main.launcher.state import LauncherState
from main.launcher.submodule_gate_test import _FRESH, _make_repo, _session  # the throwaway-repo harness
from utils import gpu_health as g

_XID154 = ("NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 "
           "(GPU Reset Required)")


def _rep(verdict):
    if verdict == g.FAULT:
        k = g.SourceRead("kernel", True, "fixture", (g.Signal("kernel", "fault", "Xid 154 (recovery action: GPU "
                                                              "Reset Required)", _XID154, 1795918673.56),))
        return g.HealthReport(g.FAULT, (g.SourceRead("nvidia-smi", True, "x"), k))
    if verdict == g.OK:
        return g.HealthReport(g.OK, (g.SourceRead("nvidia-smi", True, "x"), g.SourceRead("kernel", True, "x")))
    return g.HealthReport(g.UNKNOWN, (g.SourceRead("nvidia-smi", False, "missing"),))


class _Probe:
    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        v = self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        return _rep(v)


def _proc(rc, waits_before_exit=0, never_exits=False):
    p = MagicMock()
    p.pid = 4343
    p.returncode = rc
    p.stdout = io.BytesIO(b"")
    n = {"calls": 0}

    def _wait(timeout=None):
        n["calls"] += 1
        if n["calls"] > 200:
            raise RuntimeError("the supervisor looped: the guard under test did not end the session")
        if never_exits or n["calls"] <= waits_before_exit:
            raise subprocess.TimeoutExpired("child", timeout or 0)
        return rc
    p.wait.side_effect = _wait
    return p


@pytest.fixture
def marker(tmp_path, monkeypatch):
    path = tmp_path / "state" / "gpu_fault.json"
    monkeypatch.setenv(g.MARKER_ENV, str(path))
    return path


def _drive(tmp_path, procs, probe, *, interval_s=1e9, cmds=(), proc_box=None):
    run_dir = tmp_path / "models" / "gpu_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    ckpt = run_dir / "checkpoints" / "checkpoint_100_steps.zip"
    ckpt.write_text("x")
    watch = gate.GpuWatch(probe, interval_s=interval_s) if probe is not None else None
    ctx = _SessionCtx(child_args=["--model", str(ckpt), "--run-dir", str(run_dir)], child_env={},
                      train_script="train.py", src_dir="/src", run_dir=str(run_dir),
                      run_dir_box=[str(run_dir)], session_start=time.time(), interval_seconds=3 * 3600,
                      grace_seconds=1200.0, pin=False, gpu_watch=watch)
    q = queue.Queue()
    for c in cmds:
        q.put(c)
    with ExitStack() as st:
        popen = st.enter_context(patch("main.launcher.child.subprocess.Popen", side_effect=list(procs)))
        st.enter_context(patch("main.launcher.child.threading.Thread"))
        st.enter_context(patch("main.launcher.child.os.pipe", return_value=(3, 4)))
        st.enter_context(patch("main.launcher.child.os.close"))
        st.enter_context(patch("main.launcher.run._git_hash", return_value="abc1234"))
        st.enter_context(patch("main.launcher.run.find_latest_checkpoint", return_value=str(ckpt)))
        st.enter_context(patch("main.launcher.run._save_crash_log", return_value=None))
        st.enter_context(patch("main.launcher.run.time.sleep"))
        st.enter_context(patch("main.launcher.run.atexit.register"))
        kill = st.enter_context(patch("main.launcher.run.os.kill"))
        state = LauncherState(interval_hours=3.0)
        code = _supervise(state, q, ctx, interval_hours=3.0, grace_minutes=20.0, max_crash_restarts=3,
                          proc_box=proc_box)
    return code, popen.call_count, state.snapshot().events, kill


def test_a_crash_the_probe_calls_a_fault_is_not_restarted(tmp_path, marker):
    code, spawned, events, _ = _drive(tmp_path, [_proc(1), _proc(0)], _Probe(g.FAULT))
    assert code == LAUNCHER_GPU_FAULT == 10 and spawned == 1, (code, spawned, events)
    assert any("GPU FAULT" in e and "will NOT restart" in e for e in events), events
    m = g.read_marker()
    assert m is not None and m["cause"] == "after the child exited 1" and m["report"]["verdict"] == "FAULT"


def test_an_ok_or_unknown_probe_never_stops_a_crash_restart(tmp_path, marker):
    for v in (g.OK, g.UNKNOWN):
        sub = tmp_path / v
        code, spawned, events, _ = _drive(sub, [_proc(1), _proc(int(TrainExitCode.COMPLETE))], _Probe(v))
        assert code == 0 and spawned == 2, (v, code, spawned, events)
    assert g.read_marker() is None


def test_an_interval_restart_is_probed_too(tmp_path, marker):
    """INTERRUPTED (15) is the periodic restart: the next child would land on the card, so it is asked first."""
    code, spawned, _, _ = _drive(tmp_path, [_proc(int(TrainExitCode.INTERRUPTED)), _proc(0)], _Probe(g.FAULT))
    assert code == LAUNCHER_GPU_FAULT and spawned == 1


def test_the_periodic_probe_sigkills_a_running_child_on_a_fault(tmp_path, marker):
    probe = _Probe(g.FAULT)
    code, spawned, events, kill = _drive(tmp_path, [_proc(-9, waits_before_exit=3)], probe, interval_s=0.0)
    assert code == LAUNCHER_GPU_FAULT and spawned == 1, (code, events)
    assert kill.call_args_list[0].args == (4343, signal.SIGKILL), kill.call_args_list
    assert not any(c.args == (4343, signal.SIGTERM) for c in kill.call_args_list), "no save off a faulted card"
    assert g.read_marker()["cause"] == "periodic check while the child runs"
    assert probe.calls == 1, "the post-exit probe is skipped once a fault is recorded"


def test_an_unreapable_child_after_a_fault_ends_the_session_and_is_left_behind(tmp_path, marker, monkeypatch):
    monkeypatch.setattr(gate, "UNREAPABLE_AFTER_S", 0.0)
    box = []
    code, spawned, events, kill = _drive(tmp_path, [_proc(0, never_exits=True)], _Probe(g.FAULT), interval_s=0.0,
                                         proc_box=box)
    assert code == LAUNCHER_GPU_FAULT, (code, events)
    assert box == [], "`_reap` must not wait on the unreapable child again"
    assert any("still alive" in e and "will NOT wait" in e for e in events), events


def test_an_unreapable_child_without_a_fault_exits_11(tmp_path, marker, monkeypatch):
    """A quit SIGTERMs, the grace (patched to 0) SIGKILLs, and the child survives: the launcher stops waiting."""
    monkeypatch.setattr(gate, "UNREAPABLE_AFTER_S", 0.0)
    monkeypatch.setattr(sys.modules["main.launcher.run"], "KILL_GRACE_SECONDS", 0.0)
    code, _, events, kill = _drive(tmp_path, [_proc(0, never_exits=True)], _Probe(g.OK), cmds=["__quit__"])
    assert code == LAUNCHER_CHILD_UNREAPABLE == 11, (code, events)
    assert any(c.args == (4343, signal.SIGKILL) for c in kill.call_args_list)
    assert g.read_marker() is None


def test_a_cpu_launch_has_no_watch_and_never_probes(tmp_path, marker):
    code, spawned, _, _ = _drive(tmp_path, [_proc(1), _proc(0)], None)
    assert code == 0 and spawned == 2


# --------------------------------------------------------------------------------------------------------------
# the preflight: the real launch path and --dry-run
# --------------------------------------------------------------------------------------------------------------

def test_the_verdict():
    assert not gate.verdict_for_launch("cpu", debug=False).applies
    assert gate.verdict_for_launch("cuda", debug=False, probe_fn=_Probe(g.FAULT), marker_fn=lambda: None).refused
    assert gate.verdict_for_launch("cuda", debug=False, probe_fn=_Probe(g.OK), marker_fn=lambda: {"cause": "x"}).refused
    unknown = gate.verdict_for_launch("cuda", debug=False, probe_fn=_Probe(g.UNKNOWN), marker_fn=lambda: None)
    assert not unknown.refused and "UNKNOWN (not a refusal)" in unknown.lines()[0]
    assert gate.default_probe()().verdict == g.UNKNOWN, "the default probe is sealed under pytest"


@pytest.mark.parametrize("why", ["fault", "marker"])
def test_the_real_launch_refuses_exit_10_and_creates_nothing(why, tmp_path, run_archive, marker, monkeypatch, capsys):
    root, sha = _make_repo(tmp_path, "repo", state="ok")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gate, "default_probe", lambda: _Probe(g.FAULT if why == "fault" else g.OK))
    if why == "marker":
        g.write_marker(_rep(g.FAULT), cause="earlier run")
    created = []
    with pytest.raises(SystemExit) as e:
        _session(root, sha, monkeypatch, tmp_path, created=created, argv=_FRESH + ["--device", "cuda"])
    assert e.value.code == LAUNCHER_GPU_FAULT
    assert "gpu health   : ✗ REFUSED" in capsys.readouterr().err
    assert created == [] and list(run_archive.iterdir()) == []


@pytest.mark.parametrize("device,armed", [("cuda", True), ("cpu", False)])
def test_the_real_launch_proceeds_and_arms_the_watch_only_for_cuda(device, armed, tmp_path, run_archive, marker,
                                                                   monkeypatch):
    root, sha = _make_repo(tmp_path, "repo", state="ok")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gate, "default_probe", lambda: _Probe(g.OK))
    ctx, _ = _session(root, sha, monkeypatch, tmp_path, argv=_FRESH + ["--device", device])
    assert isinstance(ctx.gpu_watch, gate.GpuWatch) is armed


def test_dry_run_prints_the_verdict_and_fails_on_a_fault(tmp_path, run_archive, marker, monkeypatch):
    root, _sha = _make_repo(tmp_path, "repo", state="ok")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dry_run_mod, "get_repo_root", lambda *a, **k: root)
    for verdict, ok in ((g.OK, True), (g.FAULT, False)):
        monkeypatch.setattr(gate, "default_probe", lambda v=verdict: _Probe(v))
        lines = []
        code = dry_run_mod.dry_run(
            _FRESH + ["--allow-desktop-gpu", "--device", "cuda"], interval_hours=0.0, pin=True, sync_to_main=False,
            pin_commit=None, grace_minutes=1.0, max_crash_restarts=0, nice=0, out=lines.append)
        text = "\n".join(lines)
        assert "gpu health   :" in text, text
        assert (code == 0) is ok, (verdict, code, text)
