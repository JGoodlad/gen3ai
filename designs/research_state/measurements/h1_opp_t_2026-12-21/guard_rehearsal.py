"""H1 OPP-T: the two record guards rehearsed BEFORE the launch on X76 round 1's own archived records (PREREG §4.3,
§4.4; G3 SIXES' Amendment T2 is why: its guard first met a real record after the launch and fired falsely).
CPU only; it writes nothing but a stand-in record in a temporary directory. For each lineage:

 A  the control's record against ITSELF: both guards must FAIL (no lever);
 B  a STAND-IN fork record = the control's record with exactly what an H1 launch changes (``run_name``, ``run_dir``,
    ``self_play_temp`` 0.5, the typed flag appended to the recorded commands): both guards must read OK;
 C  the stand-in with the temperature recorded as 1.0 (a typed flag that did not take): both must FAIL;
 D  the stand-in with one more differing key (``ent_coef`` 0.01): the config guard must FAIL;
 E  the config guard on G3 SIXES' archived fork record, a REAL fork of the same parent trained a week after the
    control at a pin one data-only commit away: it must FAIL, and its differing keys must be exactly the pin, G3's
    own lever keys and nothing else. This is the check that no key of a real 210-key record differs by the day,
    the box state or the launch, which a stand-in cannot show;
 F  the lever guard's ``starts`` mode on G3's REAL launcher log with a stand-in child-argv record that carries the
    flag: it must find one child start and one restored-knob line, and FAIL only because that line restores
    ``self_play_temp=1.0`` (G3's forks ran at 1.0, as the control did). Only those two kinds of line are read.

    python guard_rehearsal.py > guard_rehearsal.log     # exit 0 iff every case reads as stated
"""
import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CTL = Path("/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1")
G3 = Path("/home/goodlad/gen3ai_archive/g3_sixes/finals")
G3_KEYS = ["_explicit_flags", "_matchup_spec", "_matchup_spec_hash", "run_dir", "run_name", "team_mix",
           "team_mix_sides"]                                            # G3's Amendment T2 list, on its own record


def _load(name):
    spec = importlib.util.spec_from_file_location(f"h1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CD, LG = _load("config_diff"), _load("lever_guard")


def stand_in(ctl, seed, temp=0.5):
    m = copy.deepcopy(ctl)
    old, new = f"rb_x76_swapdose_s{seed}", f"rb_h1_oppt_s{seed}"
    cli = m["cli_args"]
    cli["run_name"], cli["run_dir"] = new, cli["run_dir"].replace(old, new)
    cli["self_play_temp"] = temp
    for k in ("original_command", "launcher_command"):
        m[k] = m[k].replace(old, new) + " --self-play-temp 0.5"
    return m


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a)
    return out, buf.getvalue()


def main():
    bad = 0

    def case(label, got, want, detail=""):
        nonlocal bad
        ok = got == want
        bad += not ok
        print(f"  {'PASS' if ok else 'UNEXPECTED'}  {label}: {got}" + (f"  [{detail}]" if detail else ""))

    with tempfile.TemporaryDirectory() as _tmp:
        for seed in (7381, 7382, 7383):
            ctl = json.load(open(CTL / f"rb_x76_swapdose_s{seed}" / "metadata.json"))
            print(f"lineage s{seed}: the control's record holds {len(ctl['cli_args'])} cli_args keys, "
                  f"self_play_temp {ctl['cli_args']['self_play_temp']!r}, matchup hash "
                  f"{ctl['cli_args']['_matchup_spec_hash']} (the pin's own: "
                  f"{CD.pin_spec_hash(ctl['cli_args']['_matchup_spec'])})")
            fork = stand_in(ctl, seed)
            rc, out = quiet(CD.judge_metadata, ctl, ctl)
            case("A config guard, control against itself", "FAIL" if rc else "OK", "FAIL", out.strip().splitlines()[-1][:150])
            p = LG.judge_record(ctl, ctl, LG.probe_at_pin)
            case("A lever guard, control against itself", "FAIL" if p else "OK", "FAIL", "; ".join(p)[:150])
            rc, out = quiet(CD.judge_metadata, ctl, fork)
            case("B config guard, stand-in fork", "FAIL" if rc else "OK", "OK", out.strip().splitlines()[-1][:230])
            p = LG.judge_record(ctl, fork, LG.probe_at_pin)
            case("B lever guard, stand-in fork", "FAIL" if p else "OK", "OK", "; ".join(p)[:150])
            wrong = stand_in(ctl, seed, temp=1.0)
            rc, out = quiet(CD.judge_metadata, ctl, wrong)
            case("C config guard, the flag typed but 1.0 recorded", "FAIL" if rc else "OK", "FAIL",
                 out.strip().splitlines()[-1][:150])
            p = LG.judge_record(ctl, wrong, LG.probe_at_pin)
            case("C lever guard, the flag typed but 1.0 recorded", "FAIL" if p else "OK", "FAIL", "; ".join(p)[:150])
            extra = stand_in(ctl, seed)
            extra["cli_args"]["ent_coef"] = 0.01
            rc, out = quiet(CD.judge_metadata, ctl, extra)
            case("D config guard, one more differing key", "FAIL" if rc else "OK", "FAIL",
                 out.strip().splitlines()[-1][:150])
            g3 = json.load(open(G3 / f"rb_g3_sixes_s{seed}" / "metadata.json"))
            rc, out = quiet(CD.judge_metadata, ctl, g3)
            keys = sorted(CD._diff(CD._normalised(ctl["cli_args"]), CD._normalised(g3["cli_args"])))
            case("E config guard, G3's real fork record", "FAIL" if rc else "OK", "FAIL")
            case("E its differing keys are exactly G3's own (Amendment T2's list)", keys, G3_KEYS,
                 f"{len(g3['cli_args'])} keys in G3's record")
            log = open(G3.parent / f"launch_s{seed}.launcher.log", errors="replace").read()
            pids = LG.re.findall(r"Child PID (\d+) started", log)
            argv = "".join(f"2026-12-20 00:00:00 child {p}: python trainer --self-play-temp 0.5\n" for p in pids)
            probs, _lines = LG.judge_starts(log, argv)
            case("F lever guard `starts`, G3's real launcher log", "FAIL" if probs else "OK", "FAIL")
            case("F its only problem is the restored self_play_temp=", [p.split(" (")[0] for p in probs],
                 ["a restored-knob line lists self_play_temp="], f"{len(pids)} child start(s)")
    print("GUARD REHEARSAL " + ("PASS" if not bad else f"FAIL ({bad} unexpected)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
