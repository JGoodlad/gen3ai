"""COOL: the EFFECTIVE-LEVER guard (PREREG §4.4, §5.3). The lever is a learning-rate schedule. A record that names
the two flags does not show that the rate FOLLOWED the decay: a restart can re-seed the cosine from an
already-decayed rate (§5.4), ``--fork-lr-freeze`` holds the rate whatever the cosine says, and in the control's mode
a KL controller moves it. This guard reads the record, asks the pin's own code what it does with the recorded
arguments, and holds the LOGGED learning rate of every update to the registered decay. A frozen record of the
registration: CPU only, no model, no game, nothing created. It reads no win or evaluation figure.

    python lever_guard.py record  <control metadata.json> <fork metadata.json> [--pin-src <pin checkout>/src]
    python lever_guard.py control <control metadata.json>                      [--pin-src ...]
    python lever_guard.py curve   <fork run dir> [--final]            # PYTHONPATH = main's src, in a CPU lane
    python lever_guard.py control-curve <control run dir>             # the same
    python lever_guard.py starts  <launcher log> <child argv record> <fork run dir>

Exit 0 = ``LEVER-GUARD OK``; exit 1 = FAIL = that fork is VOID (§5.3).

``record`` (after a fork's first save and at its final), each side:

 R1  the fork's ``cli_args``: ``anneal_lr_start_steps`` 460000000, ``anneal_min_lr`` 1e-06, ``steps`` 480000170; the
     control's: both schedule keys None, the same ``steps``;
 R2  the fork's ``original_command`` types each of the two flags exactly once at those values; the control's names
     neither;
 R3  nothing else that sets the rate is on, and it is equal on both sides: ``fork_lr`` None, ``fork_lr_freeze``
     false (a frozen controller holds the rate and the cosine never runs), ``adaptive_batch`` off, ``lr`` 0.0003,
     ``min_lr`` 1e-05, ``max_lr`` None;
 R4  the pin's own code on the recorded arguments (``lr_probe_at_pin.py``, run with the ``src`` of a clean checkout
     of the pin, the parent's saved optimizer rate given as :data:`HANDOFF`). The fork: the pin builds the two-phase
     callback, in its cosine phase from the first update, not frozen; the cosine starts at the optimizer's saved
     rate; every installed rate is the registered cosine to the last bit; a KL far above or below the controller's
     band changes no rate; ``--min-lr`` and ``--max-lr`` change no rate; the rate at the target is the floor; a
     restart from a sidecar that carries the handoff reproduces the run. The control: the pin builds the pure KL
     controller, which moves the rate down above its band, up below it and holds it inside.

``curve`` (at a fork's first save with what is logged so far, at every agent wake, and with ``--final`` at its
end), on the fork's OWN rows (``main.ops.run_ref.scalar_events``):

 C1  every checkpoint sidecar in the run dir (``checkpoints/*.json``, ``final_model_interrupted.json``) carries a
     numeric ``handoff_lr`` equal to :data:`HANDOFF`, and there is at least one;
 C2  every logged ``train/learning_rate`` lies on the registered cosine: between the cosine at the row's own step
     and the cosine :data:`LAG_ROWS` rows earlier (the trainer logs an update's rate at a later dump; the first rows
     are bounded by the fork step), each bound widened by :data:`TOL`. A KL-controller step is a factor 1.2, a
     cosine re-seeded at mid-decay is a factor near 0.5 and a frozen rate drifts off within a few updates: none is
     inside the band;
 C3  ``train/lr_annealing`` (logged only by the cosine branch, never by the KL controller) has a row for all but at
     most :data:`LAG_ROWS` of the updates, each inside the same band;
 C4  with ``--final``: the last logged rate is within 10 % above the floor, the last row is within two updates of
     the target, and the run logged at least :data:`MIN_UPDATES` updates.

 REPORTED beside it, never a check: the KL per update by quarter of the run, and in how many updates it sat under
 the controller's lower band edge 0.005 (where the control's controller would have RAISED the rate).

``control-curve`` (the rehearsal's): the control's logged rates over its round 1 are all rungs of the KL
controller's ladder (0.0003 / 1.2^k) and it logged no ``train/lr_annealing`` row.

``starts`` (every start of a fork's training process; exit 1 = VOID): every ``Child PID <n> started`` line of the
launcher log has a line in the driver's child-argv record; a captured argv carries each schedule flag once at its
value; the FIRST start's ``--model`` is the parent's final; every LATER start's ``--model`` is a file inside the
fork's own run dir, is not the crash save ``final_model_exception.zip``, and has a sidecar whose ``handoff_lr`` is
:data:`HANDOFF` (§5.4: at this pin a restart from a zip with no sidecar re-seeds the cosine from the decayed rate).
"""
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
PIN_SRC = Path.home() / ".cache/gen3ai/h1_opp_t/pin_9e97cad5/src"
PY = "/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3"
START, TARGET, FLOOR = 460_000_000, 480_000_170, 1e-6
#: the rate the three parents' optimizers were saved at (``policy.optimizer.pth`` of each X74 round-4 final, read
#: 2026-12-22: one parameter group each): the KL controller's ladder, eight cuts below 0.0003
HANDOFF = 0.0003 / 1.2 ** 8
LADDER = tuple(0.0003 * 1.2 ** k for k in range(-20, 5))
UPDATE = 98_304                                     # steps an update (``rollout_target_samples``)
MIN_UPDATES = 195                                   # 19.9M steps / 98,304 = 202.5
LAG_ROWS = 2
TOL = 1e-3
KL_BAND_LOW = 0.005
FLAGS = {"--anneal-lr-start-steps": ("anneal_lr_start_steps", START), "--anneal-min-lr": ("anneal_min_lr", FLOOR)}
#: R3: what else sets the rate, and the value each must hold on both sides
OTHER_SETTERS = {"fork_lr": None, "fork_lr_freeze": False, "adaptive_batch": "off", "lr": 0.0003, "min_lr": 1e-05,
                 "max_lr": None}
EXCEPTION_ZIP = "final_model_exception.zip"
#: S: the three registered parents (PREREG §3); a first start's ``--model`` is one of them
PARENTS = tuple(f"/home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737{n}/final_model.zip" for n in (1, 2, 3))


def cosine(t):
    """The registered decay: the pin's ``TwoPhaseLRCallback._cosine_lr_at`` with the registered four numbers."""
    x = max(0.0, min(1.0, (t - START) / (TARGET - START)))
    return FLOOR + (HANDOFF - FLOOR) * 0.5 * (1.0 + math.cos(math.pi * x))


def _close(a, b, rel=1e-9):
    return isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a - b) <= rel * abs(b)


def flag_values(command, flag):
    """Every value typed after ``flag`` (or ``flag=<v>``) in a recorded command line."""
    toks = shlex.split(command or "")
    out = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == flag]
    return out + [t.split("=", 1)[1] for t in toks if t.startswith(flag + "=")]


def _typed_once_at(command, flag, value):
    got = flag_values(command, flag)
    try:
        return len(got) == 1 and float(got[0]) == float(value)
    except ValueError:
        return False


def probe_at_pin(cli_args, fork_step, pin_src=PIN_SRC):
    """R4's facts from the pin's own code (``lr_probe_at_pin.py``); raises if the checkout is not the clean pin."""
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
    req = {"cli_args": cli_args, "fork_step": int(fork_step), "optimizer_lr": HANDOFF}
    res = subprocess.run([PY, str(HERE / "lr_probe_at_pin.py")], input=json.dumps(req), capture_output=True,
                         text=True, env=env, cwd=str(top))
    if res.returncode != 0:
        raise RuntimeError(f"the probe at the pin exited {res.returncode}: {res.stderr.strip()[-600:]}")
    return json.loads(res.stdout)


def fork_step_of(meta):
    """The step the fork started at: its lineage record's ``fork_step`` (the parent's step)."""
    lin = meta.get("lineage") or {}
    step = lin.get("fork_step")
    if not isinstance(step, int) or isinstance(step, bool):
        raise ValueError(f"the record's lineage holds no integer fork_step: {step!r}")
    return step


def side_problems(who, meta, fork, probe):
    """R1 to R4 for one side's ``metadata.json`` (``fork``: the COOL fork, else the control); ``probe`` maps
    (cli_args, fork step) to R4's facts. ``[]`` = that side's record and the pin's code show its registered mode."""
    probs = []
    cli = meta.get("cli_args") or {}
    cmd = meta.get("original_command")
    for flag, (key, value) in FLAGS.items():                                                    # R1, R2
        got = cli.get(key, "<absent>")
        if fork:
            if not (_close(got, value, 0.0) and type(got) is type(value)):
                probs.append(f"{who}: cli_args.{key} is {got!r}, not {value!r}")
            if not _typed_once_at(cmd, flag, value):
                probs.append(f"{who}: original_command types {flag} as {flag_values(cmd, flag)!r}, not once at "
                             f"{value!r}")
        else:
            if got is not None:
                probs.append(f"{who}: cli_args.{key} is {got!r}, not None")
            if flag_values(cmd, flag):
                probs.append(f"{who}: original_command names {flag}")
    if cli.get("steps") != TARGET:
        probs.append(f"{who}: cli_args.steps is {cli.get('steps')!r}, not {TARGET}")
    for k, v in OTHER_SETTERS.items():                                                          # R3
        if k not in cli:
            probs.append(f"{who}: cli_args has no {k!r}")
        elif cli[k] != v or type(cli[k]) is not type(v):
            probs.append(f"{who}: cli_args.{k} is {cli[k]!r}, not {v!r}: something else would set the rate")
    try:                                                                                        # R4
        f = probe(cli, fork_step_of(meta))
    except Exception as e:  # noqa: BLE001 — a probe that cannot run is a FAIL, never a pass
        return probs + [f"{who}: the pin's own code could not be asked ({type(e).__name__}: {e})"]
    if f.get("anchors_missing") != []:
        probs.append(f"{who}: the pin's files do not hold the lines the probe restates: {f.get('anchors_missing')!r}")
    if fork:
        want = {"mode": "cosine", "callback": "TwoPhaseLRCallback", "phase_at_start": 2, "frozen": False,
                "kl_ignored": True, "monotone_down": True, "floors": {"max_lr_below_every_rate": True,
                                                                      "min_lr_above_every_rate": True}}
        off = {k: f.get(k) for k, v in want.items() if f.get(k) != v}
        if off:
            probs.append(f"{who}: the pin's code on the recorded arguments gives {off!r}, not {({k: want[k] for k in off})!r}")
        if not _close(f.get("handoff_lr"), HANDOFF):
            probs.append(f"{who}: the pin's cosine starts at {f.get('handoff_lr')!r}, not the parent's saved rate "
                         f"{HANDOFF!r}")
        if not (isinstance(f.get("max_rel_err"), float) and f["max_rel_err"] <= 1e-12):
            probs.append(f"{who}: the pin's installed rates leave the registered cosine by {f.get('max_rel_err')!r}")
        if not _close(f.get("lr_at_target"), FLOOR):
            probs.append(f"{who}: the pin's rate at the target is {f.get('lr_at_target')!r}, not the floor {FLOOR!r}")
        if not (isinstance(f.get("n_updates"), int) and f["n_updates"] >= MIN_UPDATES
                and f.get("lr_annealing_recorded") == f["n_updates"]):
            probs.append(f"{who}: the pin logged train/lr_annealing in {f.get('lr_annealing_recorded')!r} of "
                         f"{f.get('n_updates')!r} updates")
        good = (f.get("restart") or {}).get("from_a_sidecar_with_handoff") or {}
        if good.get("equals_uninterrupted") is not True or not _close(good.get("handoff_read"), HANDOFF):
            probs.append(f"{who}: at the pin a restart from a sidecar with the handoff does not reproduce the run: "
                         f"{good!r}")
    else:
        kc = f.get("kl_controller") or {}
        want = {"moved_down": True, "moved_up": True, "held_inside_band": True, "band": [KL_BAND_LOW, 0.02],
                "lr_factor": 1.2}
        off = {k: kc.get(k) for k, v in want.items() if kc.get(k) != v}
        if f.get("mode") != "kl_controller" or f.get("callback") != "AdaptivePPOCallback" or off:
            probs.append(f"{who}: the pin's code on the recorded arguments is {f.get('mode')!r} / "
                         f"{f.get('callback')!r} with {off!r}, not the live KL controller")
    return probs


def judge_record(ctl, fork, probe=probe_at_pin):
    """``record`` on two loaded ``metadata.json`` documents: the list of problems (``[]`` = OK)."""
    probs = side_problems("the control", ctl, False, probe) + side_problems("the fork", fork, True, probe)
    a, b = ctl.get("cli_args") or {}, fork.get("cli_args") or {}
    for k in OTHER_SETTERS:
        if a.get(k, "<absent>") != b.get(k, "<absent>"):
            probs.append(f"cli_args.{k} differs across the sides: control {a.get(k)!r}, fork {b.get(k)!r}")
    return probs


# ------------------------------------------------------------------------------------------- the logged rate
def band(rows, j, fork_step):
    """``(lo, hi)`` the logged rate of row ``j`` must lie in (C2): the cosine at its own step and the cosine
    :data:`LAG_ROWS` rows earlier (the fork step before that), each widened by :data:`TOL`."""
    earlier = rows[j - LAG_ROWS][0] if j >= LAG_ROWS else fork_step
    return cosine(rows[j][0]) * (1.0 - TOL), cosine(min(earlier, rows[j][0])) * (1.0 + TOL)


def curve_problems(lr_rows, anneal_rows, handoffs, fork_step, final=False):
    """C1 to C4 on plain data: ``lr_rows`` / ``anneal_rows`` are the fork's own ``(step, value)`` rows of
    ``train/learning_rate`` / ``train/lr_annealing`` in step order; ``handoffs`` maps each sidecar's name to its
    ``handoff_lr``. ``[]`` = the logged rate followed the registered decay."""
    probs = []
    if not handoffs:                                                                            # C1
        probs.append("no checkpoint sidecar in the run dir: the cosine's start is on no record")
    bad = {n: h for n, h in handoffs.items() if not _close(h, HANDOFF)}
    if bad:
        probs.append(f"{len(bad)} sidecar(s) carry a handoff_lr other than {HANDOFF!r}: "
                     f"{dict(sorted(bad.items())[:3])!r}")
    if not lr_rows:
        return probs + ["no train/learning_rate row of the fork's own"]
    for name, rows in (("train/learning_rate", lr_rows), ("train/lr_annealing", anneal_rows)):  # C2, C3
        off = []
        for j, (step, value) in enumerate(rows):
            lo, hi = band(rows, j, fork_step)
            if not lo <= value <= hi:
                off.append(f"step {step:,}: {value:.4e} outside [{lo:.4e}, {hi:.4e}]")
        if off:
            probs.append(f"{len(off)} of {len(rows)} {name} row(s) are off the registered cosine; the first: "
                         + "; ".join(off[:3]))
    if len(anneal_rows) < len(lr_rows) - LAG_ROWS:
        probs.append(f"train/lr_annealing has {len(anneal_rows)} row(s) for {len(lr_rows)} logged update(s): the "
                     f"cosine branch did not run at every update")
    if final:                                                                                   # C4
        step, value = lr_rows[-1]
        if not FLOOR * (1.0 - TOL) <= value <= FLOOR * 1.10:
            probs.append(f"the last logged rate is {value:.4e}, not within 10 % above the floor {FLOOR:.1e}")
        if step < TARGET - 2 * UPDATE:
            probs.append(f"the last logged update is at step {step:,}, more than two updates short of {TARGET:,}")
        if len(lr_rows) < MIN_UPDATES:
            probs.append(f"{len(lr_rows)} logged update(s), fewer than {MIN_UPDATES}")
    return probs


def control_curve_problems(lr_rows, anneal_rows):
    """The control's logged rates are rungs of the KL controller's ladder, and it logged no cosine row."""
    probs = []
    if not lr_rows:
        return ["no train/learning_rate row of the control's own"]
    off = sorted({v for _s, v in lr_rows if not any(_close(v, r, 1e-5) for r in LADDER)})
    if off:
        probs.append(f"the control logged rates off the controller's ladder 0.0003 / 1.2^k: {off[:4]!r}")
    if anneal_rows:
        probs.append(f"the control logged {len(anneal_rows)} train/lr_annealing row(s): it ran a cosine")
    return probs


def kl_report(kl_rows):
    """REPORTED: the median KL of each quarter of the rows, and how many sat under the controller's lower edge."""
    vals = [v for _s, v in kl_rows]
    if not vals:
        return "no train/approx_kl row"
    q = max(1, len(vals) // 4)
    med = [sorted(vals[i:i + q])[len(vals[i:i + q]) // 2] for i in range(0, len(vals), q)][:4]
    under = sum(1 for v in vals if v < KL_BAND_LOW)
    return (f"KL per update, median by quarter: {', '.join(f'{m:.4f}' for m in med)}; under the controller's lower "
            f"band edge {KL_BAND_LOW} in {under} of {len(vals)} updates")


def _own_rows(run_dir, upto=None):
    """The run's OWN rows of the three scalars (never an inherited prefix), as ``(step, value)`` lists."""
    from main.ops.run_ref import scalar_events
    tags = ("train/learning_rate", "train/lr_annealing", "train/approx_kl")
    ev = scalar_events(Path(run_dir), list(tags))
    return [[(int(e.step), float(e.value)) for e in ev.get(t, []) if upto is None or e.step <= upto] for t in tags]


def _handoffs(run_dir):
    out = {}
    for p in [*sorted(Path(run_dir).glob("checkpoints/*.json")), Path(run_dir) / "final_model_interrupted.json"]:
        if p.is_file():
            try:
                out[p.name] = json.loads(p.read_text()).get("handoff_lr")
            except ValueError:
                out[p.name] = "<unreadable>"
    return out


# ------------------------------------------------------------------------------------------------ the starts
def judge_starts(launcher_log, childargv, run_dir, parents=None, sidecar=None):
    """``starts`` on the two texts: ``(problems, lines to print)``. ``sidecar`` maps a zip path to its sidecar's
    ``handoff_lr`` (default: the ``.json`` beside it)."""
    def _beside(zip_path):
        p = Path(zip_path[:-4] + ".json" if zip_path.endswith(".zip") else zip_path + ".json")
        try:
            return json.loads(p.read_text()).get("handoff_lr")
        except (OSError, ValueError):
            return None

    sidecar = sidecar or _beside
    run_dir = str(Path(run_dir).resolve())
    probs, lines = [], []
    started = re.findall(r"Child PID (\d+) started", launcher_log)
    if not started:
        probs.append("the launcher log shows no child start")
    captured = {}
    for ln in childargv.splitlines():
        m = re.match(r"\S+ \S+ child (\d+): (.*)$", ln)
        if m:
            captured[m.group(1)] = m.group(2)
    for n, pid in enumerate(started):
        argv = captured.get(pid)
        if argv is None:
            probs.append(f"child {pid}: no line in the child-argv record")
            continue
        if argv.startswith("UNCAPTURED"):
            probs.append(f"child {pid}: its argv was not captured ({argv[:80]}): which zip it resumed is on no record")
            continue
        for flag, (_key, value) in FLAGS.items():
            if not _typed_once_at(argv, flag, value):
                probs.append(f"child {pid}: its argv types {flag} as {flag_values(argv, flag)!r}, not once at {value!r}")
        model = flag_values(argv, "--model")
        if len(model) != 1:
            probs.append(f"child {pid}: its argv names --model {model!r}")
            continue
        zip_path = model[0]
        if n == 0:
            if parents is not None and zip_path not in parents:
                probs.append(f"child {pid} (the first start): --model {zip_path} is not a registered parent")
            lines.append(f"  child {pid}: the first start, --model {zip_path}; both schedule flags typed once")
            continue
        inside = str(Path(zip_path).resolve()).startswith(run_dir + "/")
        if not inside:
            probs.append(f"child {pid} (restart {n}): --model {zip_path} is not inside the fork's run dir")
        elif Path(zip_path).name == EXCEPTION_ZIP:
            probs.append(f"child {pid} (restart {n}): it resumed the crash save {EXCEPTION_ZIP}, which has no "
                         f"sidecar at this pin: the cosine was re-seeded from the decayed rate")
        elif not _close(sidecar(zip_path), HANDOFF):
            probs.append(f"child {pid} (restart {n}): the sidecar of --model {zip_path} carries handoff_lr "
                         f"{sidecar(zip_path)!r}, not {HANDOFF!r}: the cosine was re-seeded")
        else:
            lines.append(f"  child {pid}: restart {n} from {Path(zip_path).name}, whose sidecar carries the handoff")
    lines.append(f"  {len(started)} child start(s), {max(0, len(started) - 1)} restart(s)")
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
    final = "--final" in argv
    argv = [a for a in argv if a != "--final"]

    def probe(cli, fork_step):
        f = probe_at_pin(cli, fork_step, pin_src)
        print(f"  the pin's code on the recorded args: {json.dumps(f, sort_keys=True)[:1500]}")
        return f

    if len(argv) == 3 and argv[0] == "record":
        ctl, fork = json.load(open(argv[1])), json.load(open(argv[2]))
        return _finish(judge_record(ctl, fork, probe),
                       f"the fork's record types the cosine ({START:,} -> {TARGET:,}, floor {FLOOR}) and the "
                       f"control's names none; nothing else sets the rate on either side; at the pin the fork's "
                       f"arguments give the cosine from the parent's saved rate with the KL controller unread, and "
                       f"the control's give the live KL controller")
    if len(argv) == 2 and argv[0] == "control":
        return _finish(side_problems("the control", json.load(open(argv[1])), False, probe),
                       "the control's record names no schedule flag and nothing else that sets the rate; at the pin "
                       "its arguments give the live KL controller")
    if len(argv) == 2 and argv[0] == "curve":
        meta = json.load(open(Path(argv[1]) / "metadata.json"))
        lr, anneal, kl = _own_rows(argv[1])
        hand = _handoffs(argv[1])
        print(f"  {len(lr)} train/learning_rate row(s), {len(anneal)} train/lr_annealing row(s), {len(hand)} "
              f"sidecar(s); " + (f"first rate {lr[0][1]:.4e} at step {lr[0][0]:,}, last {lr[-1][1]:.4e} at step "
                                 f"{lr[-1][0]:,}" if lr else "no rate logged"))
        print("  REPORTED: " + kl_report(kl))
        return _finish(curve_problems(lr, anneal, hand, fork_step_of(meta), final),
                       f"every logged rate lies on the registered cosine from {HANDOFF:.4e}"
                       + (f" and the run ended within 10 % of the floor {FLOOR:.1e}" if final else " so far"))
    if len(argv) == 2 and argv[0] == "control-curve":
        lr, anneal, kl = _own_rows(argv[1], upto=TARGET + UPDATE)
        print(f"  {len(lr)} train/learning_rate row(s) up to step {TARGET + UPDATE:,}: the rates "
              f"{sorted({round(v, 10) for _s, v in lr})}; {len(anneal)} train/lr_annealing row(s)")
        print("  REPORTED: " + kl_report(kl))
        return _finish(control_curve_problems(lr, anneal),
                       "the control's logged rates are rungs of the KL controller's ladder and it ran no cosine")
    if len(argv) == 4 and argv[0] == "starts":
        probs, lines = judge_starts(open(argv[1], errors="replace").read(), open(argv[2]).read(), argv[3],
                                    parents=PARENTS)
        print("\n".join(lines))
        return _finish(probs, "every start was handed both schedule flags and every restart resumed a zip whose "
                              "sidecar carries the cosine's start")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
