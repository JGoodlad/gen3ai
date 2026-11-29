"""THE GPU HEALTH PROBE (`utils/gpu_health.py`), pinned on the box's REAL kernel lines.

The fixtures are this box's own journal (`journalctl -k -o short-unix`, the host name replaced): the 2026-11-28 GSP
death that needed a reboot, the 2026-11-01 one of the same shape, the 2026-10-24/25 Xid 43s the box trained through,
and the NIC's ``r8169 ... XID 641`` boot line, which is not an NVIDIA Xid at all. Every test fails on revert of the rule
it names. No test reads this box's kernel log or nvidia-smi: every source is injected.
"""
import json
import subprocess
import sys

import pytest

from utils import gpu_health as g

# 2026-11-28 (boot -1): the lines that matter, in log order, plus noise the probe must ignore.
INCIDENT_2026_11_28 = """\
1793719312.643942 host kernel: r8169 0000:08:00.0 eth0: RTL8125B, 9c:6b:00:85:5a:9c, XID 641, IRQ 97
1793722398.186946 host kernel: NVRM: loading NVIDIA UNIX Open Kernel Module for x86_64  595.99.02  Release Build  (dvs-builder@U22-I3-AF05-06-2)  Wed Aug 26 05:20:50 UTC 2026
1795918640.431967 host kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 622324875 heartbeat 622278900 heartbeatWithOffsetMs 622278900 diff 45975 timeout 5200
1795918640.432145 host kernel: NVRM: GPU0 nvAssertFailedNoLog: Assertion failed: !pKernelGsp->bPollingForRpcResponse @ kernel_gsp.c:2727
1795918640.432167 host kernel: NVRM: GPU0 _issueRpcAndWait: rpcRecvPoll failed with status 0x00000040 for fn 76 sequence 1799851!
1795918670.433021 host kernel: NVRM: GPU0 kgmmuInvalidateTlb_GM107: TLB invalidation failed waiting for completion (status=0x00000065) for PDB 0x00000000, vaspaceFlags 0x0, scope 0x0, GFID 0
1795918670.433151 host kernel: NVRM: GPU0 kgmmuCheckMemSubsysError_IMPL: Memory Subsystem Error detected. kgmmuInvalidateTlb with sysmembar failed.
1795918670.433187 host kernel: NVRM: GPU0 _kgspLogRpcTimeout: ********************************* GSP Timeout **********************************
1795918670.433272 host kernel: NVRM: Xid (PCI:0000:01:00): 175, pid=2639006, name=python3, Timeout after 30s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 1799850 (0x20800a70 0x0).
1795918673.435147 host kernel: NVRM: GPU0 kgspDumpMailbox_TU102: GSP: MAILBOX(0) = 0x251738F4
1795918673.561408 host kernel: NVRM: GPU0 nvAssertFailedNoLog: Assertion failed: GPU marked for reset @ kernel_gsp.c:2612
1795918673.561478 host kernel: NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
1795918674.560957 host kernel: NVRM: GPU0 subdeviceCtrlCmdMcServiceInterrupts_IMPL: NVRM_RPC: NV2080_CTRL_CMD_MC_SERVICE_INTERRUPTS failed with error 0x62
"""

# 2026-11-01 (boot -2): the same death, after two Xid 43s the box trained through.
INCIDENT_2026_11_01 = """\
1792869696.978009 host kernel: NVRM: Xid (PCI:0000:01:00): 43, pid=409839, name=python3, channel 0x00000008
1792942673.925138 host kernel: NVRM: Xid (PCI:0000:01:00): 43, pid=1125527, name=python3, channel 0x00000008
1793521115.715168 host kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 2519768761 heartbeat 2519722259 heartbeatWithOffsetMs 2519722259 diff 46502 timeout 5200
1793521145.716373 host kernel: NVRM: Xid (PCI:0000:01:00): 175, pid=1101108, name=python, Timeout after 30s of waiting for RPC response from GPU0 GSP! Expected function 103 (GSP_RM_ALLOC) sequence 2221809 (0x20800a70 0x0).
1793521148.847379 host kernel: NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
"""

# A healthy boot: the NIC line, the driver load, Xid 43s (one application's channel; the box kept training).
HEALTHY_WITH_XID43 = """\
1793719312.643942 host kernel: r8169 0000:08:00.0 eth0: RTL8125B, 9c:6b:00:85:5a:9c, XID 641, IRQ 97
1793722398.186946 host kernel: NVRM: loading NVIDIA UNIX Open Kernel Module for x86_64  595.99.02  Release Build  (dvs-builder@U22-I3-AF05-06-2)  Wed Aug 26 05:20:50 UTC 2026
1792869696.978009 host kernel: NVRM: Xid (PCI:0000:01:00): 43, pid=409839, name=python3, channel 0x00000008
"""

SMI_HEALTHY = """\
==============NVSMI LOG==============
Attached GPUs                                          : 1
GPU 00000000:01:00.0
    Product Name                                       : NVIDIA GeForce RTX 3080 Ti
    GPU Recovery Action                                : None
    Fan Speed                                          : 30 %
    Retired Pages
        Pending Page Blacklist                         : N/A
"""


def _kernel(text, **kw):
    return g.SourceRead("kernel", True, "fixture", g.classify_kernel_lines(g.parse_journal(text), **kw))


def _smi(stdout=SMI_HEALTHY, rc=0, status="ok", stderr=""):
    return g.parse_nvidia_smi(g.CmdResult(status, rc, stdout, stderr, detail=status))


def _report(kernel, smi=None):
    smi = smi or _smi()
    return g.HealthReport(g.verdict_of(smi, kernel), (smi, kernel))


# --------------------------------------------------------------------------------------------------------------
# the kernel log
# --------------------------------------------------------------------------------------------------------------

def test_the_2026_11_28_incident_is_a_FAULT_naming_xid_175_154_and_the_gsp_heartbeat():
    rep = _report(_kernel(INCIDENT_2026_11_28))
    assert rep.verdict == g.FAULT and rep.exit_code == g.EXIT_FAULT == 3
    whats = {s.what for s in rep.faults}
    assert {"Xid 175 (GSP RPC timeout)", "Xid 154 (recovery action: GPU Reset Required)",
            "GSP heartbeat timed out", "memory subsystem error", "GSP timeout", "GPU marked for reset"} <= whats, whats
    assert rep.line().startswith("gpu_health: FAULT — ")


def test_the_2026_11_01_incident_is_a_FAULT_too():
    assert _report(_kernel(INCIDENT_2026_11_01)).verdict == g.FAULT


def test_the_nic_xid_641_line_is_not_an_nvidia_xid():
    nic = INCIDENT_2026_11_28.splitlines()[0]
    assert "XID 641" in nic
    assert g.classify_kernel_line(g.parse_journal(nic)[0][1]) is None


def test_an_xid_43_is_advisory_never_a_fault():
    rep = _report(_kernel(HEALTHY_WITH_XID43))
    assert rep.verdict == g.OK
    assert [s.what for s in rep.advisories] == ["Xid 43"]
    assert "advisory Xid 43" in rep.line()


def test_every_reset_class_xid_is_a_fault_and_154_is_judged_by_its_action():
    for xid in g.RESET_CLASS_XIDS:
        s = g.classify_kernel_line(f"NVRM: Xid (PCI:0000:01:00): {xid}, pid=1, name=python3, x")
        assert s is not None and s.kind == "fault", xid
    back = g.classify_kernel_line("NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x1 "
                                  "(GPU Reset Required) to 0x0 (None)")
    assert back.kind == "clear"


def test_a_recovery_back_to_none_or_a_driver_reload_supersedes_the_faults_before_it():
    later = INCIDENT_2026_11_28 + (
        "1795919000.000000 host kernel: NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x1 "
        "(GPU Reset Required) to 0x0 (None)\n")
    assert _report(_kernel(later)).verdict == g.OK
    reload = INCIDENT_2026_11_28 + ("1795919000.000000 host kernel: NVRM: loading NVIDIA UNIX Open Kernel Module "
                                    "for x86_64  595.99.02\n")
    assert _report(_kernel(reload)).verdict == g.OK
    # ...but a fault AFTER the clear stands
    again = later + ("1795919100.000000 host kernel: NVRM: Xid (PCI:0000:01:00): 79, pid=1, GPU has fallen off "
                     "the bus.\n")
    assert _report(_kernel(again)).verdict == g.FAULT


def test_an_operator_clear_acknowledges_the_kernel_lines_before_it():
    assert _report(_kernel(INCIDENT_2026_11_28, acknowledged_until=1795918700.0)).verdict == g.OK
    assert _report(_kernel(INCIDENT_2026_11_28, acknowledged_until=1795918650.0)).verdict == g.FAULT


def test_kmsg_records_parse_to_the_same_verdict():
    recs = ["6,100,1000000,-;r8169 0000:08:00.0 eth0: RTL8125B, XID 641, IRQ 97\n",
            "4,200,622358005000,-;NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) "
            "to 0x1 (GPU Reset Required)\n SUBSYSTEM=pci\n"]
    lines = g.parse_kmsg_records(recs, boot_epoch=1000.0)
    assert lines[1][0] == pytest.approx(1000.0 + 622358.005)
    assert _report(g.SourceRead("kernel", True, "kmsg", g.classify_kernel_lines(lines))).verdict == g.FAULT


def test_journal_unreadable_falls_back_to_kmsg_then_degrades_to_unreadable():
    empty = lambda argv, t: g.CmdResult("ok", 0, "", "")             # noqa: E731 (journal: no permission)
    kmsg = lambda: ["4,1,5000000,-;NVRM: Xid (PCI:0000:01:00): 175, pid=1, x\n"]  # noqa: E731
    src = g.read_kernel_log(empty, kmsg_reader=kmsg)
    assert src.readable and src.detail == "/dev/kmsg" and src.faults

    def denied():
        raise PermissionError(13, "Permission denied")
    src = g.read_kernel_log(empty, kmsg_reader=denied)
    assert not src.readable and "Permission denied" in src.detail


# --------------------------------------------------------------------------------------------------------------
# nvidia-smi
# --------------------------------------------------------------------------------------------------------------

def test_healthy_nvidia_smi_is_clean_and_ok():
    smi = _smi()
    assert smi.readable and not smi.faults
    assert _report(_kernel(HEALTHY_WITH_XID43), smi).verdict == g.OK


@pytest.mark.parametrize("text,what", [
    (SMI_HEALTHY.replace("Action                                : None", "Action : GPU Reset"), "recovery action"),
    (SMI_HEALTHY.replace("30 %", "ERR!"), "ERR!"),
    (SMI_HEALTHY + "    Temperature : [GPU requires reset]\n", "requires reset"),
])
def test_nvidia_smi_fault_fields(text, what):
    smi = _smi(text)
    assert smi.faults and any(what in s.what for s in smi.faults), smi
    assert _report(_kernel(HEALTHY_WITH_XID43), smi).verdict == g.FAULT


def test_nvidia_smi_lost_device_is_a_fault_even_with_a_nonzero_exit():
    smi = _smi("", rc=15, stderr="Unable to determine the device handle for GPU0000:01:00.0: Unknown Error")
    assert smi.faults


def test_nvidia_smi_unreadable_is_unknown_never_ok():
    smi = _smi("", rc=9, stderr="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
    assert not smi.readable and not smi.faults
    assert _report(_kernel(HEALTHY_WITH_XID43), smi).verdict == g.UNKNOWN
    missing = g.parse_nvidia_smi(g.CmdResult("missing", detail="`nvidia-smi` is not on PATH"))
    assert _report(_kernel(HEALTHY_WITH_XID43), missing).verdict == g.UNKNOWN
    # ...unless the kernel says FAULT
    assert _report(_kernel(INCIDENT_2026_11_28), missing).verdict == g.FAULT


def test_an_nvidia_smi_stuck_after_sigkill_is_a_fault():
    smi = g.parse_nvidia_smi(g.CmdResult("stuck", detail="still alive after SIGKILL"))
    assert smi.faults


def test_run_bounded_kills_a_hung_command_and_never_waits_unbounded():
    res = g.run_bounded([sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=0.3)
    assert res.status == "timeout", res
    assert g.run_bounded(["definitely-not-a-binary-gen3ai"], 1.0).status == "missing"


def test_probe_never_raises_and_combines_both_sources():
    def runner(argv, t):
        if argv[0] == "nvidia-smi":
            return g.CmdResult("ok", 0, SMI_HEALTHY, "")
        return g.CmdResult("ok", 0, INCIDENT_2026_11_28, "")
    rep = g.probe(runner=runner, use_clear_history=False)
    assert rep.verdict == g.FAULT and json.loads(json.dumps(rep.to_dict()))["verdict"] == "FAULT"

    def boom(argv, t):
        raise RuntimeError("x")
    assert g.probe(runner=boom, kmsg_reader=lambda: [], use_clear_history=False).verdict == g.UNKNOWN


# --------------------------------------------------------------------------------------------------------------
# the marker
# --------------------------------------------------------------------------------------------------------------

def test_the_real_marker_is_sealed_under_pytest(monkeypatch):
    monkeypatch.delenv(g.MARKER_ENV, raising=False)
    assert g.read_marker() is None
    with pytest.raises(g.MarkerPathUnsealed):
        g.write_marker(_report(_kernel(INCIDENT_2026_11_28)), cause="t")


def test_marker_write_read_clear_and_the_clear_acknowledges_the_kernel(tmp_path, monkeypatch):
    monkeypatch.setenv(g.MARKER_ENV, str(tmp_path / "gpu_fault.json"))
    rep = _report(_kernel(INCIDENT_2026_11_28))
    g.write_marker(rep, cause="periodic check", run_dir="/r", child_pid=7)
    m = g.read_marker()
    assert m["cause"] == "periodic check" and m["child_pid"] == 7 and m["report"]["verdict"] == "FAULT"
    monkeypatch.setattr(g, "_boot_epoch", lambda: 0.0)
    rec = g.clear_marker("reset with nvidia-smi -r")
    assert rec["marker"]["cause"] == "periodic check" and g.read_marker() is None
    assert g.last_clear_epoch() == pytest.approx(rec["cleared_epoch"])
    # a clear from an EARLIER boot acknowledges nothing now
    monkeypatch.setattr(g, "_boot_epoch", lambda: rec["cleared_epoch"] + 10)
    assert g.last_clear_epoch() is None
    with pytest.raises(ValueError):
        g.clear_marker("  ")


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(g.MARKER_ENV, str(tmp_path / "gpu_fault.json"))
    fault = _report(_kernel(INCIDENT_2026_11_28))
    monkeypatch.setattr(g, "probe", lambda **k: fault)
    assert g.main([]) == 3
    assert capsys.readouterr().out.startswith("gpu_health: FAULT")
    assert g.main(["--json"]) == 3
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAULT"
    monkeypatch.setattr(g, "probe", lambda **k: _report(_kernel(HEALTHY_WITH_XID43)))
    assert g.main([]) == 0
    monkeypatch.setattr(g, "probe", lambda **k: _report(_kernel(HEALTHY_WITH_XID43), _smi("", status="missing")))
    assert g.main([]) == 4
    assert g.main(["marker"]) == 0
    g.write_marker(fault, cause="t")
    assert g.main(["marker"]) == 3
    assert g.main(["clear", "--reason", "rebooted"]) == 0 and g.main(["marker"]) == 0


def test_the_module_opens_no_cuda_context():
    """The probe is safe beside a live run: it imports neither torch nor pynvml."""
    code = ("import sys; import utils.gpu_health; "
            "bad = {'torch', 'pynvml'} & set(sys.modules); assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
