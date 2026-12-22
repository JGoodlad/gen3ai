"""The CPU lane (``utils.cpu_lane``) against the REAL kernel: a command started in it cannot open the driver's nodes.

The proof never depends on a GPU: ``$GEN3AI_CPU_LANE_ALSO_DENY`` puts two harmless character devices (``/dev/zero``,
``/dev/full``) under the same rule as ``/dev/nvidia*``, and each test asserts they OPEN outside the lane and not inside it. On a
box with the driver, every existing node is then tried too, from a process that has just proved its lane on the stand-ins;
never while the GPU-fault marker stands (nothing may touch a faulted card). Every test fails when ``argv`` stops applying the
domain.
"""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List

import pytest

from main import ladder_guard as LG
from main.anchors import session as AS
from main.anchors.peers import PeerPlan
from main.b1 import resume_check
from main.human_data import audit, hteams
from main.live import master_series as MS
from main.reads import runner as RN
from utils import cpu_lane as C
from utils import gpu_health, procfs
from utils.contention import scale_timeout
from utils.paths import repo_path

STAND_INS = ("zero", "full")
_SH = str(repo_path("scripts", "ops", "cpu_lane.sh"))
#: Prints ``{path: errno or 0}`` for the paths it is given, each tried read-only, write-only and read-write.
_OPEN = textwrap.dedent("""
    import json, os, sys
    out = {}
    for p in sys.argv[1:]:
        got = []
        for how in (os.O_RDONLY, os.O_WRONLY, os.O_RDWR):
            try:
                os.close(os.open(p, how))
                got.append(0)
            except OSError as e:
                got.append(e.errno)
        out[p] = got
    print(json.dumps(out))
""")
_REFUSED, _OPENS = [13, 13, 13], [0, 0, 0]


@pytest.fixture
def env() -> Dict[str, str]:
    return {**os.environ, C.ALSO_DENY_ENV: ",".join(STAND_INS), "CUDA_VISIBLE_DEVICES": ""}


def _run(cmd: List[str], env: Dict[str, str], **kw) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=scale_timeout(60), **kw)


def _py(code: str, *args: str) -> List[str]:
    return [sys.executable, "-c", textwrap.dedent(code), *args]


def _nodes(*names: str) -> List[str]:
    return [f"/dev/{n}" for n in names]


# ------------------------------------------------------------------------------------------------ the enforcement
def test_a_denied_node_opens_outside_the_lane_and_never_inside_it(env, tmp_path):
    cmd = _py(_OPEN, *_nodes(*STAND_INS, "null"), str(tmp_path / "f"))
    (tmp_path / "f").write_text("x")
    want = {str(tmp_path / "f"): _OPENS, "/dev/null": _OPENS}
    assert json.loads(_run(cmd, env).stdout) == {**want, "/dev/zero": _OPENS, "/dev/full": _OPENS}
    for start in (C.argv(cmd), [_SH, *cmd]):
        r = _run(start, env)
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout) == {**want, "/dev/zero": _REFUSED, "/dev/full": _REFUSED}


def test_every_descendant_inherits_the_lane_whatever_it_does_with_its_environment(env):
    """A grandchild in its own session with an EMPTY environment (so no variable carries anything) is still refused."""
    r = _run(C.argv(_py("""
        import subprocess, sys
        print(subprocess.run([sys.executable, "-c", sys.argv[1], "/dev/zero"], env={}, start_new_session=True,
                             capture_output=True, text=True).stdout)
    """, _OPEN)), env)
    assert json.loads(r.stdout) == {"/dev/zero": _REFUSED}, r.stderr


def test_every_existing_nvidia_node_is_refused(env, monkeypatch):
    nodes = sorted(str(p) for p in Path("/dev").glob("nvidia*") if p.is_char_device())
    nodes += sorted(str(p) for p in Path("/dev/dri").glob("*") if p.is_char_device())
    if not nodes:
        pytest.skip("no /dev/nvidia* or /dev/dri node on this box (the stand-ins prove the lane)")
    monkeypatch.delenv("PYTEST_CURRENT_TEST")           # the REAL marker: under pytest its path is sealed
    marker = gpu_health.marker_path()
    monkeypatch.undo()
    if marker.exists():
        pytest.skip(f"the GPU-fault marker {marker} stands: nothing may try a node of a faulted card (the stand-ins prove "
                    "the lane); re-run this test once it is cleared")
    r = _run(C.argv(_py("""
        import json, subprocess, sys
        def tried(*paths):
            return json.loads(subprocess.run([sys.executable, "-c", sys.argv[1], *paths], capture_output=True, text=True).stdout)
        proof = tried("/dev/zero", "/dev/full")
        if proof != {"/dev/zero": [13] * 3, "/dev/full": [13] * 3}:
            sys.exit(f"the lane is NOT in force ({proof}): no driver node was tried")
        print(json.dumps(tried(*sys.argv[2:])))
    """, _OPEN, *nodes)), env)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {n: _REFUSED for n in nodes}


def test_the_denied_names():
    for n in ("nvidia0", "nvidia17", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset", "nvidia-caps", "dri"):
        assert C.denied(f"/dev/{n}"), n
    for p in ("/dev/null", "/dev/shm", "/dev/pts", "/dev/fuse", "/srv/nvidia0", "/dev/shm/nvidia0"):
        assert not C.denied(p), p


def test_what_a_lane_must_not_break(env, tmp_path):
    """Cross-directory rename and link (refused by a domain that forgets ``REFER``), shared memory, a pty, a socket."""
    r = _run(C.argv(_py("""
        import os, pty, socket, sys
        from multiprocessing import shared_memory
        d = sys.argv[1]
        for x in "ab":
            os.mkdir(f"{d}/{x}")
        open(f"{d}/a/f", "w").write("x")
        os.rename(f"{d}/a/f", f"{d}/b/f")
        os.link(f"{d}/b/f", f"{d}/a/g")
        m = shared_memory.SharedMemory(create=True, size=64); m.close(); m.unlink()
        pty.openpty()
        s = socket.socket(socket.AF_UNIX); os.chdir(d); s.bind("s"); s.listen()
        c = socket.socket(socket.AF_UNIX); c.connect("s")
        t = socket.create_server(("127.0.0.1", 0)); socket.create_connection(t.getsockname()).close()
        print("ok")
    """, str(tmp_path))), env)
    assert r.stdout.strip() == "ok", r.stderr


# ------------------------------------------------------------------------------------------------ in place
def test_the_command_replaces_the_launcher_and_inherits_everything(env):
    """Same pid (so ``Popen.pid`` is the job's), group, session, nice, affinity, descriptor and environment, and SIGPIPE as
    ``Popen`` leaves it."""
    code = """
        import json, os, signal, sys
        env = open("/proc/self/environ", "rb").read().decode()
        ign = int(next(l for l in open("/proc/self/status") if l.startswith("SigIgn")).split()[1], 16)
        print(json.dumps([os.getpid(), os.getpgid(0), os.getsid(0), os.nice(0), sorted(os.sched_getaffinity(0)),
                          os.getcwd(), os.read(int(sys.argv[1]), 9).decode(), sorted(env.split(chr(0)))]))
    """
    def go(lane: bool) -> list:
        r, w = os.pipe()
        os.write(w, b"inherited")
        os.close(w)
        cmd = ["nice", "-n", "3", *(C.argv(_py(code, str(r))) if lane else _py(code, str(r)))]
        p = subprocess.Popen(cmd, env={k: v for k, v in env.items() if not k.startswith("LC_")}, cwd="/", pass_fds=(r,),
                             stdout=subprocess.PIPE, text=True, start_new_session=True)
        out = json.loads(p.communicate(timeout=scale_timeout(60))[0])
        os.close(r)
        assert out[:3] == [p.pid] * 3
        return out[3:]
    assert go(lane=True) == go(lane=False)


@pytest.mark.parametrize("how,want", [("import sys; sys.exit(0)", 0), ("import sys; sys.exit(37)", 37),
                                      ("import os; os.kill(os.getpid(), 9)", -9), ("import os; os.abort()", -6)])
def test_the_exit_status_is_the_commands_own(env, how, want):
    assert _run(C.argv(_py(how)), env).returncode == want


def test_a_missing_command_is_127(env):
    r = _run(C.argv(["/no/such/command"]), env)
    assert r.returncode == 127 and "cannot run '/no/such/command'" in r.stderr


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_the_kill_path_reaches_the_command_and_its_group(env, sig):
    p = subprocess.Popen(C.argv(_py("""
        import subprocess, sys, time
        w = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        print(w.pid, flush=True)
        time.sleep(600)
    """)), env=env, stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert p.stdout is not None
    worker = int(p.stdout.readline())
    os.killpg(p.pid, sig)
    assert p.wait(timeout=scale_timeout(30)) == -sig
    end = time.monotonic() + scale_timeout(30)
    while procfs.pid_alive(worker) and time.monotonic() < end:
        time.sleep(0.02)
    p.stdout.close()
    assert not procfs.pid_alive(worker)


# ------------------------------------------------------------------------------------------------ fail closed
@pytest.mark.parametrize("break_it", ["no landlock", "a refused rule"])
def test_a_lane_that_cannot_be_put_in_force_runs_nothing(monkeypatch, capsys, break_it):
    def fail(*_a):
        raise OSError(1, "refused")

    if break_it == "no landlock":
        monkeypatch.setattr(C, "abi", lambda: 0)
    else:
        monkeypatch.setattr(C, "_allow", fail)
    monkeypatch.setattr(C.os, "execvpe", lambda *a: pytest.fail("the command ran outside a lane"))
    with pytest.raises(SystemExit) as e:
        C.run(["true"])
    assert e.value.code == C.EXIT_NO_LANE and "did NOT run" in capsys.readouterr().err


def test_an_inherited_descriptor_on_a_denied_node_is_refused(env):
    with open("/dev/zero", "rb") as f:
        r = _run(C.argv(["echo", "ran"]), env, pass_fds=(f.fileno(),))
    assert r.returncode == C.EXIT_NO_LANE and r.stdout == "" and "already open on /dev/zero" in r.stderr


# ------------------------------------------------------------------------------------------------ who goes through it
def _probe_plan(tmp_path: Path) -> PeerPlan:
    return PeerPlan(label="p", argv=_py(_OPEN + "sys.exit(5)", "/dev/zero"), cwd=tmp_path,
                    env={k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}, ready_pattern="zero",
                    log_path=tmp_path / "peer.log")


def test_every_peer_is_started_in_a_lane(env, tmp_path, monkeypatch):
    """Whatever the plan's own environment says of the GPU: a peer is CPU-only."""
    monkeypatch.setenv(C.ALSO_DENY_ENV, "zero")
    plan = _probe_plan(tmp_path)
    p = AS.start_peer(plan)
    assert p.wait(timeout=scale_timeout(60)) == 5, "the peer's own exit status"
    assert json.loads(plan.log_path.read_text()) == {"/dev/zero": _REFUSED}


def test_the_master_series_peer_is_started_in_a_lane(tmp_path, monkeypatch):
    from main.anchors import config, peers

    monkeypatch.setenv(C.ALSO_DENY_ENV, "zero")
    plan = _probe_plan(tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: type("Cfg", (), {"opponent": lambda self, n: None})())
    monkeypatch.setitem(peers.PEERS, "metamon", type("P", (), {"plan": staticmethod(lambda **kw: plan)}))
    with pytest.raises(RuntimeError, match="the Metamon peer exited 5"):
        monkeypatch.setattr(plan, "ready_pattern", "never")
        MS.start_metamon("Kakuna", 9999, "a", "b", 1, tmp_path, 0)
    assert json.loads(plan.log_path.read_text()) == {"/dev/zero": _REFUSED}


def test_a_reads_child_outside_mem_cap_is_started_in_a_lane(tmp_path, monkeypatch):
    monkeypatch.setenv(C.ALSO_DENY_ENV, "zero")
    monkeypatch.setattr(RN, "_ARCH_KEYS", {})
    (tmp_path / "model_config.json").write_text("{}")
    copy = str(tmp_path / "m.zip")
    py = tmp_path / "py"
    py.write_text(f"#!{sys.executable}\nimport json, sys\ntry:\n    open('/dev/zero'); got = 'opened'\n"
                  "except PermissionError:\n    got = 'refused'\nprint(json.dumps({sys.argv[-1]: [['zero', got]]}))\n")
    py.chmod(0o755)
    assert RN.arch_keys([copy], py=str(py)) == {copy: (("zero", "refused"),)}


def test_the_offline_tools_children_are_started_in_a_lane(tmp_path, monkeypatch):
    """The human-data audit's Metamon process, the human-teams pin interpreter, the BOUNDARY-1 resume smoke's launcher."""
    head = C.argv([])

    def laned(argv: List[str]) -> bool:
        return list(argv[:len(head)]) == head and len(argv) > len(head)

    monkeypatch.setenv(C.ALSO_DENY_ENV, "zero")
    code = "try:\n    open('/dev/zero'); print('opened')\nexcept PermissionError:\n    print('refused')"
    assert hteams._pin_python(tmp_path, code) == "refused\n"
    seen: List[List[str]] = []
    (tmp_path / "export.jsonl").write_text("")
    monkeypatch.setattr(audit.subprocess, "call", lambda argv, **kw: seen.append(argv) or 0)
    assert audit.kakuna(tmp_path, False, None, None, 0) == 0

    class Stop(Exception):
        pass

    def popen(argv, **kw):
        seen.append(argv)
        raise Stop

    monkeypatch.setattr(resume_check, "guarded_popen", popen)
    with pytest.raises(Stop):
        resume_check.run_smoke(str(tmp_path / "smoke"))
    assert len(seen) == 2 and all(laned(a) for a in seen), seen


# ------------------------------------------------------------------------------------------------ /proc from inside
def test_no_deletion_check_takes_a_process_the_lane_hides_for_a_closed_file(env, tmp_path):
    """A thin, a worktree removal and the temp sweep each ask "does anyone hold this?" of every process's ``cwd`` / ``fd``.
    From inside a lane the answer is unknown: each refuses. A REAL process outside the lane stands in the directory."""
    sweep = str(repo_path("scripts", "ops", "tmp_sweep.py"))
    held = tmp_path / "held"
    held.mkdir()
    old = time.time() - 30 * 3600
    os.utime(held, (old, old))
    p = subprocess.Popen(["sleep", "600"], cwd=held, stdin=subprocess.DEVNULL)
    try:
        r = _run(C.argv(_py("""
            import sys
            from main.ops.archive_grooming import dryrun
            from utils.history_rewrite import report
            try:
                print("thin", dryrun._open_by_other_process(sys.argv[1]))
            except dryrun.ThinRefused as e:
                print("thin", "CPU lane" in str(e))
            print("worktree", ["CPU lane" in x for x in report.worktree_busy(sys.argv[1])])
        """, str(held))), env)
        assert r.stdout.splitlines() == ["thin True", "worktree [True]"], r.stdout + r.stderr
        r = _run(C.argv([sys.executable, sweep, "--root", str(tmp_path), "--apply"]), env)
        assert r.returncode == 2 and "REFUSING --apply" in r.stdout and held.is_dir(), r.stdout + r.stderr
    finally:
        p.kill()
        p.wait()


def test_a_lock_held_outside_the_lane_is_still_seen_from_inside_it(env, tmp_path):
    """The capped job's question about its own ancestor ("does it hold the slot?"): its ``fdinfo`` is withheld, and "no"
    would queue the nested job behind its own parent."""
    f = tmp_path / "slot.lock"
    cmd = C.argv(_py("""
        import os, sys
        from utils import procfs as P
        pid, key = os.getppid(), P.file_key(sys.argv[1])
        print(P.withheld(pid), P.withheld(os.getpid()), P.holds_lock(pid, key), P.holds_lock(os.getpid(), key))
    """, str(f)))
    with open(f, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert _run(cmd, env).stdout.split() == ["True", "False", "True", "False"]
        fcntl.flock(fh, fcntl.LOCK_UN)
        assert _run(cmd, env).stdout.split() == ["True", "False", "False", "False"]


def test_the_ladder_guard_counts_an_ancestor_whose_environment_the_lane_withholds(env):
    """A process that cleared its own agent markers is given away by its ancestors'; a lane must not hide them."""
    clean = {k: v for k, v in env.items() if k not in LG.AGENT_ENV_MARKERS}
    r = _run(C.argv(_py("from main import ladder_guard as G; print(G.agent_session_reasons())")), clean)
    assert f"withheld: a CPU lane) on ancestor process {os.getpid()}" in r.stdout, r.stdout + r.stderr
