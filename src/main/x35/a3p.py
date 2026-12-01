"""X35-A3′ (the A3 PREREG's §15, Amendment 1, 2026-11-28): its KIT ARMS, the pre-GO build its §15.12 item 1 names.

A3′ is phase 2 of X35-A3 with exploiters that are ALREADY BANKED. Two kinds of arm, all at the CE-3d training pin
(``batch.CE3D_PIN``; the production side pin cannot load X71's files, §15.3):

* **the main forks**, ``a3p`` at seeds 3501-3503 (:data:`FORK_SEEDS`): P* + 20M, P*'s recipe untyped, meeting NINE
  frozen exploiters as stable opponents in 40 % of self-play with PFSP (§15.3)::

      --model <P*> --behaviour-check warn --steps <P*'s step + 20,000,000> --checkpoint-every-steps 1000000
      --device cuda --stable-opponents <the nine> --stable-opponent-selfplay-share 0.4 --stable-opponent-pfsp
      --magnet-kl-coef 0 --seed <3501|3502|3503> --run-name rb_x35_a3p_s<seed>

  The nine are READ from the registered list ``a3prime/opponents_a3p.json`` (:func:`load_opponents`: the file itself
  must hash to :data:`OPPONENTS_SHA256`), in its order, and EVERY one's ``final_model.zip`` is re-hashed against it
  at every build (:func:`fork_spec`; §15.9: a moved file is VOID). The call record's P* must be the list's parent.
* **the decider's responders** (§15.4), six kit arms (:data:`RESPONDER_ARMS`), one per target final: the three A3′
  finals and C0's finals s3501-s3503. The argv is X71's exactly, built by X71's own builder with the target as its
  argument (``x71.responder_argv``); the kit seed is the responder's TRAINING seed, **7113 only**
  (:data:`RESP_SEEDS`); the run is ``rb_x35_a3pr_<a3p|c0>s<target seed>_s7113``. A C0 target is BANKED: judged by the
  list's sha256 and step, never a placeholder. An A3′ target does not exist until its fork ends: one that exists is
  judged in full by its own record (:func:`_recorded_fork_problems`: §15.9's recipe rows and its recorded pins), and a
  missing one is a refusal, except under ``describe --plan`` (``arm_chain plan`` only), where it is a DECLARED
  PLACEHOLDER judged for shape only (X71's pattern for X70; never a launch argv).

**The gate** (:func:`registration_problem`, read by ``batch._a3p_status``): the arms are allowed only while §15 is in
the checkout's PREREG as the registered amendment (its heading and its ``REGISTERED 2026-11-28`` status line). A3's
own ``a3`` arm is untouched and stays PENDING: no phase-1 record will ever exist (§15.12).

    python -m main.x35.a3p hash-check [--models-dir D] [--call R]   # §15.13 item 3: P*, C0 s3501-s3503 and the nine
                                                                   # hash to opponents_a3p.json (exit 0 / 1)
    python -m main.x35.a3p banner                                   # §15.3's REQUIRED fork banner, from the list
    python -m main.x35.a3p first-table --log F [--log G]            # §15.3's two first-table rows: 0 PASS, 1 FAIL,
                                                                   # 3 PENDING (a row not logged yet)

Nothing here launches, trains, plays or reads a result; ``models/`` is only hashed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from main.x35 import x71 as _X71
from main.x35.refpop import sha256_file

#: kit.Arm.phase of an A3′ decider responder (0 single, 1 exploiters, 2 folded in, 3 a G-E reader, 4 R0, 5 X71's).
RESP_PHASE = 6
#: The registration: the A3 PREREG (``batch.A3_PREREG``), whose §15 governs A3′ and nothing else.
A3P_PREREG = "designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md"
#: §15's heading line and the start of its status line: the arms are allowed only while both are in the checkout.
SECTION_HEADING = "## 15. Amendment 1 (2026-11-28): A3′, phase 2 with exploiters that are already banked"
SECTION_STATUS = "**Status: REGISTERED 2026-11-28 as a dated amendment"
TAG = "A3 PREREG §15 (Amendment 1, A3′)"
#: The registered list of the nine exploiters, the parent and the three control finals (§15.2), and its own sha256:
#: an edit to the list is a change to the registration and refuses every build.
OPPONENTS_FILE = "designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16/a3prime/opponents_a3p.json"
OPPONENTS_SHA256 = "a3c80909a30e2453c484516055fafa0a0650ce749de26c98e4c50706daf19b76"
OPPONENTS_SCHEMA = "x35_a3prime_opponents_v1"
N_OPPONENTS = 9
#: every arm trains at the CE-3d training pin [§15.3, §15.4; = batch.CE3D_PIN = x71.PIN]
PIN = _X71.PIN
#: the main forks [§15.3]
FORK_ARM = "a3p"
FORK_SEEDS = (3501, 3502, 3503)
FORK_RUN = "rb_x35_a3p_s{seed}"
L_FORK = 20_000_000
#: what follows the spec in the fork's lever: share 0.4 with PFSP (A3 §2.2's phase-2 recipe), the magnet typed off
FORK_LEVER_TAIL = ("--stable-opponent-selfplay-share", "0.4", "--stable-opponent-pfsp", "--magnet-kl-coef", "0")
#: every opponent pilots its own five-team offense pin; the banner names the first file of each [§15.3]
BANNER_PIN_FILE = "9eb3abdc52876a63.txt"
#: §15.3: the first logged table of a fork must carry these rows (A3 §2.3's arithmetic: 0.4 x 0.9). The log PADS the
#: key column (``|    stable_fraction                 | 0.36     |``), so the registered text is matched as a row,
#: never as a literal substring.
FIRST_TABLE_ROWS: Tuple[Tuple[str, str], ...] = (("stable_fraction", "0.36"), ("nonbot_fraction", "0.9"))
#: the decider's responders [§15.4]: ONE training seed for all six, used by no other run or kit arm
RESP_SEEDS = (7113,)
L_RESP = _X71.L_RESP
RESP_RUN = "rb_x35_a3pr_{side}s{tseed}_s{{seed}}"
#: kit arm -> (the target's kit arm, the target's seed), in §15.8's launch order: the two sides interleaved
RESPONDER_ARMS: Dict[str, Tuple[str, int]] = {f"a3pr_{side}s{s}": (side, s)
                                              for s in FORK_SEEDS for side in (FORK_ARM, "c0")}
TARGET_RUN = {FORK_ARM: FORK_RUN, "c0": "rb_x35_c0_s{seed}"}
#: §15.9's rows a fork's own record must show before a responder may fork it
FORK_ENT_COEF = 0.05
FORK_N_EPOCHS = 10
FORK_EFFECTIVE_BATCH = 65_536
#: the declared marker a PLACEHOLDER target carries where a real one carries its final's sha256
PLACEHOLDER_SHA = "<sha256 of the target's final, judged by the kit when its a3p fork ends>"
PLACEHOLDER_MODE = _X71.PLACEHOLDER_MODE
_SHA64 = re.compile(r"[0-9a-f]{64}")


class A3PError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- the registration
def registration_problem(prereg: Optional[str] = None) -> Optional[str]:
    """Why §15 is NOT the registered amendment in this checkout (None when it is): the PREREG is missing, holds no
    §15 heading, or §15's status line no longer opens ``REGISTERED 2026-11-28`` (a withdrawn or superseded section
    is rewritten by its own dated amendment, never left to launch)."""
    from utils.paths import repo_path

    p = repo_path(prereg or A3P_PREREG)
    if not p.is_file():
        return f"its PREREG {prereg or A3P_PREREG} is not in this checkout yet"
    lines = p.read_text(encoding="utf-8").splitlines()
    if SECTION_HEADING not in lines:
        return f"its PREREG {prereg or A3P_PREREG} holds no §15 (Amendment 1, A3′) yet"
    i = lines.index(SECTION_HEADING)
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
    if not any(x.startswith(SECTION_STATUS) for x in lines[i + 1:j]):
        return (f"§15 of {prereg or A3P_PREREG} no longer carries the status line '{SECTION_STATUS} …': A3′ is not "
                "the registered amendment in this checkout")
    return None


# ------------------------------------------------------------------------------------------ the registered list
def shape_problems(doc: Mapping[str, Any]) -> List[str]:
    """Every way ``doc`` is not a well-formed list of the registration (structure only; no file is opened)."""
    probs: List[str] = []
    if doc.get("schema") != OPPONENTS_SCHEMA:
        probs.append(f"schema {doc.get('schema')!r} != {OPPONENTS_SCHEMA!r}")
    opps = doc.get("opponents")
    if not isinstance(opps, list) or len(opps) != N_OPPONENTS:
        return probs + [f"it names {len(opps) if isinstance(opps, list) else 'no'} opponents, not {N_OPPONENTS}"]
    for e in [*opps, doc.get("parent") or {}, *(doc.get("control_finals") or [])]:
        if not (isinstance(e, dict) and e.get("run") and e.get("path") and isinstance(e.get("step"), int)
                and _SHA64.fullmatch(str(e.get("sha256")))):
            probs.append(f"an entry without run / path / step / a 64-hex sha256: {e!r}"[:200])
    if probs:
        return probs
    for key in ("run", "label", "sha256"):
        vals = [e.get(key) for e in opps]
        if None in vals or len(set(vals)) != len(vals):
            probs.append(f"the opponents' {key} values are not {N_OPPONENTS} distinct ones")
    for e in opps:
        if not str(e["path"]).endswith(f"/{e['run']}/final_model.zip"):
            probs.append(f"{e['run']}: its path {e['path']} is not its run's final_model.zip")
        if e.get("eval_label") != f"ext_{e.get('label')}":
            probs.append(f"{e['run']}: eval label {e.get('eval_label')!r} is not ext_<label>")
    if doc.get("stable_opponents_spec") != ",".join(f"{e['path']}:{e.get('label')}" for e in opps):
        probs.append("stable_opponents_spec is not the opponents' <path>:<label> list in order")
    want = [TARGET_RUN["c0"].format(seed=s) for s in FORK_SEEDS]
    if [e["run"] for e in doc.get("control_finals") or []] != want:
        probs.append(f"control_finals are not {want}")
    out = {e.get("run") for e in doc.get("excluded") or []}
    if out & {e["run"] for e in opps}:
        probs.append(f"an EXCLUDED run is among the opponents: {sorted(out & {e['run'] for e in opps})}")
    return probs


def load_opponents(path: Optional[str] = None) -> Dict[str, Any]:
    """The registered list, refused unless the FILE hashes to :data:`OPPONENTS_SHA256` and is well formed."""
    from utils.paths import repo_path

    p = Path(path) if path else repo_path(OPPONENTS_FILE)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise A3PError(f"the registered opponents list {p} is unreadable ({exc})") from exc
    sha = hashlib.sha256(raw).hexdigest()
    if sha != OPPONENTS_SHA256:
        raise A3PError(f"{p} has sha256 {sha[:12]}, not the registered {OPPONENTS_SHA256[:12]} ({TAG} §15.2: the "
                       "registered list moved; a change to it is a new dated amendment)")
    doc = dict(json.loads(raw))
    probs = shape_problems(doc)
    if probs:
        raise A3PError(f"{p} is malformed: " + "; ".join(probs))
    return doc


def _run_dir_of(path: str) -> Path:
    p = Path(path)
    return p.parent.parent if p.parent.name == "checkpoints" else p.parent


def check_parent(doc: Mapping[str, Any], call: Mapping[str, Any]) -> None:
    """The call record's P* IS the list's parent (run, step, sha256): §15.3 forks ``rb_x26_s2601`` @280,000,170."""
    p, want = call["pstar"], doc["parent"]
    got = (_run_dir_of(str(p["path"])).name, int(p["step"]), p.get("sha256"))
    if got != (want["run"], int(want["step"]), want["sha256"]):
        raise A3PError(f"the call record's P* ({got[0]} @{got[1]:,}, sha256 {str(got[2])[:12]}) is not the registered "
                       f"parent {want['run']} @{int(want['step']):,} sha256 {want['sha256'][:12]} ({TAG} §15.3)")


def fork_spec(doc: Mapping[str, Any], models_dir: str) -> str:
    """The forks' ``--stable-opponents`` value: the nine as ``<models_dir>/<run>/final_model.zip:<label>`` in the
    registered order, EVERY file re-hashed against the list now. A missing or moved file refuses the build."""
    parts, probs = [], []
    for e in doc["opponents"]:
        z = Path(models_dir) / e["run"] / "final_model.zip"
        if not z.is_file():
            probs.append(f"{e['run']}: no final_model.zip under {models_dir}")
        else:
            got = sha256_file(z)
            if got != e["sha256"]:
                probs.append(f"{e['run']}: final_model.zip has sha256 {got[:12]}, not the registered "
                             f"{e['sha256'][:12]}")
        parts.append(f"{z}:{e['label']}")
    if probs:
        raise A3PError(f"{TAG} §15.9: an opponent's file is not the registered one (VOID): " + "; ".join(probs))
    return ",".join(parts)


def fork_lever(call: Mapping[str, Any], *, doc: Optional[Mapping[str, Any]] = None,
               models_dir: Optional[str] = None) -> List[str]:
    """``a3p``'s lever. ``models_dir`` defaults to the archive P* sits in (the call record's own path), so the argv
    of the real call is the registered one token for token."""
    doc = load_opponents() if doc is None else doc
    check_parent(doc, call)
    md = models_dir or str(_run_dir_of(str(call["pstar"]["path"])).parent)
    return ["--stable-opponents", fork_spec(doc, md), *FORK_LEVER_TAIL]


def fork_banner(doc: Optional[Mapping[str, Any]] = None) -> str:
    """§15.3's REQUIRED launcher banner of a fork (the format string at the pin, ``matchup_setup.py``): all nine in
    spec order, each piloting ITS OWN pin, at share 0.4 with the default mastery bar."""
    doc = load_opponents() if doc is None else doc
    labels = ", ".join(f"{e['eval_label']} [pilots ITS OWN pin: {BANNER_PIN_FILE}]" for e in doc["opponents"])
    return (f"[STABLE] {N_OPPONENTS} cross-run opponent(s): {labels} — eval greedy; training ≤40% of self-play "
            "until mastered (win_rate ≥ 80%)")


# ------------------------------------------------------------------------------------------------ the responders
def target_of(arm: str) -> Tuple[str, int]:
    if arm not in RESPONDER_ARMS:
        raise A3PError(f"arm {arm!r} is not an A3′ responder arm ({sorted(RESPONDER_ARMS)})")
    return RESPONDER_ARMS[arm]


def run_format(arm: str) -> str:
    """The kit's run-name format of ``arm`` (``{seed}`` left to fill)."""
    side, tseed = target_of(arm)
    return RESP_RUN.format(side=side, tseed=tseed)


def target_run(arm: str) -> str:
    side, tseed = target_of(arm)
    return TARGET_RUN[side].format(seed=tseed)


def _final(arm: str, models_dir: str) -> Path:
    return Path(models_dir).resolve() / target_run(arm) / "final_model.zip"


def placeholder_target(arm: str, models_dir: str, floor: int) -> Dict[str, Any]:
    """The DECLARED PLACEHOLDER of an A3′ final that does not exist yet: the registered run, the path its final
    lands at, the step floor as its step, the hash a declared marker. For planning only."""
    if target_of(arm)[0] != FORK_ARM:
        raise A3PError(f"{arm}: its target {target_run(arm)} is BANKED (a registered sha256): it takes no placeholder")
    return {"run": target_run(arm), "path": str(_final(arm, models_dir)), "step": int(floor),
            "sha256": PLACEHOLDER_SHA, "standin": False, "placeholder": True}


def _recorded_fork_problems(run_dir: Path) -> List[str]:
    """§15.9's record rows of an A3′ fork (a VOID fork is never a responder's target): ``ent_coef`` 0.05,
    ``magnet_kl_coef`` 0, 10 epochs, effective batch 65,536, and no recorded pin but the CE-3d training pin."""
    from main.x35.batch import BatchError, recorded_pins, same_sha

    name = run_dir.name
    try:
        md = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        pins = recorded_pins(str(run_dir))
    except (OSError, ValueError, BatchError) as exc:
        return [f"{name}: metadata.json is unreadable ({exc})"]
    probs = []
    ent, mag = md.get("ent_coef"), md.get("magnet_kl_coef")
    if not isinstance(ent, (int, float)) or float(ent) != FORK_ENT_COEF:
        probs.append(f"{name}: recorded ent_coef {ent!r}, not {FORK_ENT_COEF}")
    if not isinstance(mag, (int, float)) or float(mag) != 0.0:
        probs.append(f"{name}: recorded magnet_kl_coef {mag!r}, not 0")
    epochs = (md.get("cli_args") or {}).get("n_epochs")
    if epochs != FORK_N_EPOCHS:
        probs.append(f"{name}: recorded n_epochs {epochs!r}, not {FORK_N_EPOCHS}")
    bs, acc = md.get("batch_size"), md.get("grad_accum_steps")
    if not (isinstance(bs, int) and isinstance(acc, int) and bs * acc == FORK_EFFECTIVE_BATCH):
        probs.append(f"{name}: recorded batch_size {bs!r} x grad_accum_steps {acc!r} is not the effective batch "
                     f"{FORK_EFFECTIVE_BATCH:,}")
    bad = sorted({h for h in pins if not same_sha(h, PIN)})
    if not pins or bad:
        probs.append(f"{name}: recorded pin(s) {[h[:12] for h in bad] or 'none'}, not only {PIN[:12]}")
    return [f"{p} ({TAG} §15.9)" for p in probs]


def target(arm: str, models_dir: str, *, floor: int, plan: bool = False,
           doc: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``arm``'s target: ``{run, path, step, sha256, standin, placeholder}``. ``floor`` is the step a finished A3′
    fork reaches at least (P*'s step + 20,000,000, from the call record). A final that exists is judged in full and
    a problem is a refusal: a C0 final by the registered list's sha256 and step, an A3′ final by its length and its
    own record. A missing one is a refusal too, except an A3′ final under ``plan`` (:func:`placeholder_target`)."""
    from main.x35.kit import KitError, _final_step

    side, _tseed = target_of(arm)
    run, z = target_run(arm), _final(arm, models_dir)
    if not z.is_file():
        if plan and side == FORK_ARM:
            return placeholder_target(arm, models_dir, floor)
        raise A3PError(f"{run}: no final_model.zip under {models_dir} (a responder forks a FINISHED target only"
                       + ("; `describe --plan` builds it from a declared placeholder, never a launch" if
                          side == FORK_ARM else "") + ")")
    try:
        step = _final_step(str(z))
    except KitError as exc:
        raise A3PError(str(exc)) from exc
    sha = sha256_file(z)
    probs: List[str] = []
    if side == FORK_ARM:
        if step < floor:
            probs.append(f"{run}: final at {step:,} < {floor:,} (the fork did not reach its registered length)")
        probs += _recorded_fork_problems(z.parent)
    else:
        doc = load_opponents() if doc is None else doc
        want = next(e for e in doc["control_finals"] if e["run"] == run)
        if sha != want["sha256"]:
            probs.append(f"{run}: final_model.zip has sha256 {sha[:12]}, not the registered {want['sha256'][:12]} "
                         f"({TAG} §15.13 item 3: the file moved)")
        if step != int(want["step"]):
            probs.append(f"{run}: final at {step:,}, not the registered {int(want['step']):,}")
    if probs:
        raise A3PError("; ".join(probs))
    return {"run": run, "path": str(z), "step": step, "sha256": sha, "standin": False, "placeholder": False}


def build_responder_argv(arm: str, seed: int, target: Mapping[str, Any], *, run_name: str, behaviour: str = "warn",
                         ckpt_every: str = "1000000", plan: bool = False) -> List[str]:
    """The trainer argv of one decider responder: X71's builder on ``target``. A PLACEHOLDER target is taken only
    with ``plan``: an argv built from it is never a launch."""
    target_of(arm)
    if seed not in RESP_SEEDS:
        raise A3PError(f"seed {seed} is not registered for {arm} ({list(RESP_SEEDS)})")
    if target.get("run") != target_run(arm):
        raise A3PError(f"{arm}: its target is {target_run(arm)}, not {target.get('run')!r}")
    if target.get("placeholder") and not plan:
        raise A3PError(f"{arm}: a PLACEHOLDER target is for planning only, never a launch argv "
                       f"({target_run(arm)} has no final yet)")
    return _X71.responder_argv(target, seed, run_name=run_name, behaviour=behaviour, ckpt_every=ckpt_every)


def responder_banner(arm: str) -> str:
    """§15.9's REQUIRED launch-log line of a responder: its target as the SOLE opponent (the eval label of an
    ``--exploiter`` given as a run's file is ``ext_<run>``)."""
    return f"[EXPLOITER] training vs ext_{target_run(arm)} as the SOLE opponent every episode"


def first_table_check(text: str) -> Tuple[str, List[str]]:
    """§15.3 / §15.9 on a fork's log: ``(PASS | FAIL | PENDING, lines)``. The FIRST logged value of each row of
    :data:`FIRST_TABLE_ROWS` must be the registered one, compared as text (rule 8: no tolerance; a later table may
    differ once an exploiter is mastered, which is REPORTED, never VOID). PENDING while a row has not been logged."""
    status, lines = "PASS", []
    for key, want in FIRST_TABLE_ROWS:
        m = re.search(rf"^\|\s+{re.escape(key)}\s+\|\s+(\S+)\s+\|\s*$", text, re.M)
        if m is None:
            status = "PENDING" if status == "PASS" else status
            lines.append(f"{key}: not logged yet")
        elif m.group(1) != want:
            status = "FAIL"
            lines.append(f"{key}: first logged {m.group(1)}, not {want} ({TAG} §15.9: VOID)")
        else:
            lines.append(f"{key} | {want}: as registered")
    return status, lines


# -------------------------------------------------------------------------------- §15.13 item 3: the hash check
def hash_check(models_dir: str, call: Optional[Mapping[str, Any]] = None,
               doc: Optional[Mapping[str, Any]] = None) -> Tuple[bool, List[str]]:
    """``(ok, lines)``: P*, C0 s3501-s3503 and the nine opponents under ``models_dir`` each hash to the registered
    list (and, with ``call``, the call record's P* is the list's parent). One line a file; a missing file fails."""
    doc = load_opponents() if doc is None else doc
    ok, lines = True, []
    if call is not None:
        try:
            check_parent(doc, call)
            lines.append("the call record's P* is the registered parent")
        except A3PError as exc:
            ok = False
            lines.append(f"FAIL: {exc}")
    par = doc["parent"]
    rows = [("P*", par["run"], Path(str(par["path"])).relative_to(_run_dir_of(str(par["path"]))), par["sha256"])]
    rows += [("C0 final", e["run"], Path("final_model.zip"), e["sha256"]) for e in doc["control_finals"]]
    rows += [("opponent", e["run"], Path("final_model.zip"), e["sha256"]) for e in doc["opponents"]]
    for what, run, rel, want in rows:
        z = Path(models_dir) / run / rel
        got = sha256_file(z) if z.is_file() else None
        good = got == want
        ok = ok and good
        lines.append(f"{'ok  ' if good else 'FAIL'}: {what} {run}/{rel}: "
                     + (f"sha256 {want[:12]} as registered" if good else
                        f"sha256 {got[:12] if got else 'MISSING'}, not the registered {want[:12]}"))
    lines.append(f"{len(rows)} file(s) against {OPPONENTS_FILE} (sha256 {OPPONENTS_SHA256[:12]}): "
                 + ("ALL MATCH" if ok else "NOT ALL MATCH"))
    return ok, lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x35.a3p", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash-check", help="§15.13 item 3: P*, C0 s3501-s3503 and the nine hash to the registered list")
    h.add_argument("--models-dir", default=None, help="default: main's models/")
    h.add_argument("--call", default=None, help="the frozen production R file: its P* must be the list's parent")
    sub.add_parser("banner", help="print §15.3's REQUIRED fork banner, built from the registered list")
    f = sub.add_parser("first-table", help="§15.3: a fork's first logged stable_fraction / nonbot_fraction rows")
    f.add_argument("--log", action="append", required=True, help="a log holding the fork's tables (repeatable)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "banner":
            print(fork_banner())
            return 0
        if a.cmd == "first-table":
            status, lines = first_table_check("".join(Path(x).read_text(errors="replace") for x in a.log
                                                      if Path(x).is_file()))
            for x in lines:
                print(f"[x35 a3p] first-table: {x}")
            print(f"[x35 a3p] first-table: {status}")
            return {"PASS": 0, "FAIL": 1}.get(status, 3)
        from utils.paths import main_models_dir

        call = json.loads(Path(a.call).read_text()) if a.call else None
        ok, lines = hash_check(a.models_dir or str(main_models_dir() or ""), call)
        for x in lines:
            print(f"[x35 a3p] hash-check: {x}")
        return 0 if ok else 1
    except (A3PError, OSError, ValueError) as exc:
        print(f"[x35 a3p] REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
