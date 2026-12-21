"""H1 OPP-T: the EFFECTIVE-LEVER guard (PREREG §4.4, §5.3). The lever is not on the recipe surface, no startup
banner prints it and the matchup record does not carry it, so a fork could run at the wrong temperature with every
other guard green. This guard says where the record shows the pool opponents at 0.5 in a fork and at 1.0 in the
control, and what the pin's own collector does with those recorded arguments. A frozen record of the registration:
CPU only, no model, no game, nothing created.

    python lever_guard.py record  <control metadata.json> <fork metadata.json> [--pin-src <pin checkout>/src]
    python lever_guard.py control <control metadata.json>                      [--pin-src ...]
    python lever_guard.py starts  <launcher log> <child argv record>

``record`` (after a fork's first save and at its final; exit 0 = ``LEVER-GUARD OK``, exit 1 = FAIL = that fork is
VOID). For EACH side, with T = 0.5 for the fork and 1.0 for the control:

 R1  ``cli_args.self_play_temp`` is exactly T and ``cli_args.self_play`` is true;
 R2  the fork's ``original_command`` types ``--self-play-temp 0.5`` exactly once; the control's does not name the flag
     (its 1.0 was restored from its parent's record by the launcher);
 R3  the flag's OTHER consumers at the pin are off, so the pool routes are all it reaches: ``eval_sentinel_greedy``
     true (in-loop sentinels play the argmax whatever the temperature), ``promotion_sprt`` false,
     ``fork_fraction`` 0.0, no stable opponent, no exploiter; the newest ``matchup_history`` entry is a ``self_play``
     mix whose ``eval_opponent_play`` is ``greedy``. These must also be EQUAL across the two sides;
 R4  the pin's own code (``lever_probe_at_pin.py``, run with the ``src`` of a clean checkout of the pin): the plan
     built from the recorded arguments has at least one pool slot, every pool route stochastic at exactly T, no
     other policy route; the opponent server's table reads ``{"pool": T}`` in the collector's ``keyed`` mode, not
     forced greedy; and the server's draw at that temperature realises the policy sharpened to T (within two
     counts in 100,000 an action) and, for the fork, sits at least 0.05 away from the unsharpened policy.

``control`` runs R1 to R4 on the control's record alone (the rehearsal before a launch). ``starts`` (every start of
a fork's training process, crash restarts included; exit 1 = VOID): every ``Child PID <n> started`` line of the
launcher log has a line in the driver's child-argv record; a captured argv carries ``--self-play-temp 0.5`` exactly
once; no ``recipe:`` restored-knob line of the launcher log lists ``self_play_temp=`` (a restored value would mean
the typed flag was dropped). A start whose argv could not be captured (the child was gone) is printed as
``UNCAPTURED`` and is not a FAIL: that start rests on its restored-knob line and on ``record``.
"""
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
PIN_SRC = Path.home() / ".cache/gen3ai/h1_opp_t/pin_9e97cad5/src"
PY = "/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3"
FLAG, KEY = "--self-play-temp", "self_play_temp"
T_FORK, T_CTL = 0.5, 1.0
GRID_TOL = 2e-5                                     # two counts in 100,000 (the probe's grid)
MIN_SHIFT = 0.05                                    # the fork's draw must sit this far from the unsharpened policy
#: R3: the flag's other consumers, and the value each must hold on both sides
OTHER_CONSUMERS = {"eval_sentinel_greedy": True, "promotion_sprt": False, "fork_fraction": 0.0,
                   "stable_opponents": None, "exploiter": None}


def flag_values(command):
    """Every value typed after ``--self-play-temp`` (or ``--self-play-temp=<v>``) in a recorded command line."""
    toks = shlex.split(command or "")
    out = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == FLAG]
    return out + [t.split("=", 1)[1] for t in toks if t.startswith(FLAG + "=")]


def probe_at_pin(cli_args, pin_src=PIN_SRC):
    """R4's facts from the pin's own code (``lever_probe_at_pin.py``); raises if the checkout is not the clean pin."""
    top = Path(pin_src).resolve().parent
    head = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != PIN:
        raise RuntimeError(f"{top} is at {head}, not the pin {PIN}")
    dirty = subprocess.run(["git", "-C", str(top), "status", "--porcelain", "--untracked-files=no"], check=True,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"{top} is not a clean checkout of the pin: {dirty[:200]}")
    env = {"PYTHONPATH": str(pin_src), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin",
           "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run([PY, str(HERE / "lever_probe_at_pin.py")], input=json.dumps({"cli_args": cli_args}),
                         capture_output=True, text=True, env=env, cwd=str(top))
    if res.returncode != 0:
        raise RuntimeError(f"the probe at the pin exited {res.returncode}: {res.stderr.strip()[-600:]}")
    return json.loads(res.stdout)


def side_problems(who, meta, temp, probe):
    """R1 to R4 for one side's ``metadata.json`` at its registered temperature; ``probe`` maps cli_args to R4's
    facts. ``[]`` = that side's record shows its pool opponents sampling at ``temp``."""
    probs = []
    cli = meta.get("cli_args") or {}
    got = cli.get(KEY)
    if not (isinstance(got, float) and got == temp):                                               # R1
        probs.append(f"{who}: cli_args.{KEY} is {got!r}, not {temp!r}")
    if cli.get("self_play") is not True:
        probs.append(f"{who}: cli_args.self_play is {cli.get('self_play')!r}, not True")
    typed = flag_values(meta.get("original_command"))                                              # R2
    want = [] if temp == T_CTL else [repr(temp)]
    if [str(float(v)) if _is_number(v) else v for v in typed] != want:
        probs.append(f"{who}: original_command types {FLAG} as {typed!r}, not {want!r}")
    for k, v in OTHER_CONSUMERS.items():                                                           # R3
        if k not in cli:
            probs.append(f"{who}: cli_args has no {k!r}")
        elif cli[k] != v or type(cli[k]) is not type(v):
            probs.append(f"{who}: cli_args.{k} is {cli[k]!r}, not {v!r}: the flag would reach more than the pool")
    hist = meta.get("matchup_history") or []
    spec = (hist[-1].get("spec") if hist and isinstance(hist[-1], dict) else None) or {}
    if spec.get("mix_kind") != "self_play":
        probs.append(f"{who}: the newest matchup_history entry's mix_kind is {spec.get('mix_kind')!r}, not 'self_play'")
    if (spec.get("eval_opponent_play") or {}).get("kind") != "greedy":
        probs.append(f"{who}: the newest matchup_history entry's eval_opponent_play is "
                     f"{spec.get('eval_opponent_play')!r}, not greedy")
    try:                                                                                           # R4
        f = probe(cli)
    except Exception as e:  # noqa: BLE001 — a probe that cannot run is a FAIL, never a pass
        return probs + [f"{who}: the pin's own code could not be asked ({type(e).__name__}: {e})"]
    if not (isinstance(f.get("pool_slots"), int) and f["pool_slots"] >= 1):
        probs.append(f"{who}: the pin's plan has {f.get('pool_slots')!r} pool slots")
    if f.get("pool_route_temps") != [temp] or f.get("pool_routes_stochastic") is not True:
        probs.append(f"{who}: the pin's pool routes are at {f.get('pool_route_temps')!r} "
                     f"(stochastic {f.get('pool_routes_stochastic')!r}), not all stochastic at {temp!r}")
    if f.get("other_policy_routes") != []:
        probs.append(f"{who}: the pin's plan has other policy routes {f.get('other_policy_routes')!r}")
    if f.get("server_temps") != {"pool": temp} or f.get("server_force_greedy") is not False \
            or f.get("server_sampling") != "keyed":
        probs.append(f"{who}: the pin's opponent server reads temperatures {f.get('server_temps')!r}, force_greedy "
                     f"{f.get('server_force_greedy')!r}, sampling {f.get('server_sampling')!r}")
    d = f.get("draw") or {}
    if not (isinstance(d.get("max_abs_vs_sharpened"), float) and d["max_abs_vs_sharpened"] <= GRID_TOL
            and d.get("illegal_drawn") == 0):
        probs.append(f"{who}: the pin's keyed draw does not realise the policy sharpened to {temp!r}: {d!r}")
    elif temp != T_CTL and not d.get("max_abs_vs_policy", 0.0) >= MIN_SHIFT:
        probs.append(f"{who}: the pin's keyed draw at {temp!r} is within {MIN_SHIFT} of the unsharpened policy: {d!r}")
    return probs


def _is_number(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def judge_record(ctl, fork, probe=probe_at_pin):
    """``record`` on two loaded ``metadata.json`` documents: the list of problems (``[]`` = OK)."""
    probs = side_problems("the control", ctl, T_CTL, probe) + side_problems("the fork", fork, T_FORK, probe)
    a, b = ctl.get("cli_args") or {}, fork.get("cli_args") or {}
    for k in OTHER_CONSUMERS:
        if a.get(k, "<absent>") != b.get(k, "<absent>"):
            probs.append(f"cli_args.{k} differs across the sides: control {a.get(k)!r}, fork {b.get(k)!r}")
    return probs


def judge_starts(launcher_log, childargv):
    """``starts`` on the two texts: ``(problems, lines to print)``."""
    probs, lines = [], []
    started = re.findall(r"Child PID (\d+) started", launcher_log)
    if not started:
        probs.append("the launcher log shows no child start")
    captured = {}
    for ln in childargv.splitlines():
        m = re.match(r"\S+ \S+ child (\d+): (.*)$", ln)
        if m:
            captured[m.group(1)] = m.group(2)
    for pid in started:
        argv = captured.get(pid)
        if argv is None:
            probs.append(f"child {pid}: no line in the child-argv record")
        elif argv.startswith("UNCAPTURED"):
            lines.append(f"  child {pid}: UNCAPTURED ({argv}); it rests on its restored-knob line and on `record`")
        elif [str(float(v)) if _is_number(v) else v for v in flag_values(argv)] != [repr(T_FORK)]:
            probs.append(f"child {pid}: its argv types {FLAG} as {flag_values(argv)!r}, not once at {T_FORK!r}")
        else:
            lines.append(f"  child {pid}: its argv carries {FLAG} {T_FORK} once")
    restored = [ln for ln in launcher_log.splitlines() if "recipe:" in ln and "restored" in ln]
    if len(restored) < len(started):
        probs.append(f"{len(restored)} restored-knob line(s) for {len(started)} child start(s)")
    for ln in restored:
        if f"{KEY}=" in ln:
            probs.append(f"a restored-knob line lists {KEY}= (the typed flag was dropped): {ln.strip()[:160]}")
    lines.append(f"  {len(started)} child start(s), {len(restored)} restored-knob line(s), none listing {KEY}=")
    return probs, lines


def _finish(probs, ok):
    if probs:
        print("LEVER-GUARD FAIL: " + "; ".join(probs))
        return 1
    print("LEVER-GUARD OK: " + ok)
    return 0


def main(argv):
    pin_src = PIN_SRC
    if "--pin-src" in argv:
        i = argv.index("--pin-src")
        pin_src = Path(argv[i + 1])
        del argv[i:i + 2]

    def probe(cli):
        f = probe_at_pin(cli, pin_src)
        print(f"  the pin's code on the recorded args: {json.dumps(f, sort_keys=True)}")
        return f

    if len(argv) == 3 and argv[0] == "record":
        ctl, fork = json.load(open(argv[1])), json.load(open(argv[2]))
        return _finish(judge_record(ctl, fork, probe),
                       f"the fork's record shows the pool opponents sampling at {T_FORK} and the control's at "
                       f"{T_CTL}; the flag's other consumers are off on both sides; the pin's own plan, server "
                       f"table and keyed draw agree")
    if len(argv) == 2 and argv[0] == "control":
        return _finish(side_problems("the control", json.load(open(argv[1])), T_CTL, probe),
                       f"the control's record shows the pool opponents sampling at {T_CTL}, the flag untyped and "
                       f"its other consumers off; the pin's own plan, server table and keyed draw agree")
    if len(argv) == 3 and argv[0] == "starts":
        probs, lines = judge_starts(open(argv[1], errors="replace").read(), open(argv[2]).read())
        print("\n".join(lines))
        return _finish(probs, f"every start of the training process was handed {FLAG} {T_FORK}")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
