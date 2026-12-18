"""X72's FINALS: the archive copies every cross and read plays (PREREG §3), and the banked finals beside them.

After every round the chain copies each lineage's ``final_model.zip``, ``final_model.magnet.pt``,
``model_config.json`` and ``metadata.json`` to ``<archive>/x72_swap_plateau/finals/r<k>/rb_x72_swapplat_s734N/``
(``<archive>`` = ``utils.paths.gen3ai_archive_dir()``) and records their sha256 in ``finals.json`` beside them: the
next round overwrites the run dir's final, so nothing of X72 ever plays a run dir's live file.

* :func:`archive` is that copy step. It hashes each source file before and after the copy and the copy itself (a
  file that moved under the copy is a refusal), never overwrites a different existing copy, and is a no-op on a
  round already archived with the same bytes. The PREREG names ``finals.json`` and not its fields; the schema
  (:data:`SCHEMA`) is this module's, and :func:`load_final` reads nothing else.
* :func:`load_c0` is the eight banked C0 finals (the columns of §9's second end cross), each in the run archive at
  its REGISTERED sha256 (:data:`C0`, pinned by test to ``read_spec_kakuna.json``).
* :func:`load_final` is the ONLY way a tool takes a final. Round 0 is the banked swap final of the lineage, in the
  run archive, at its REGISTERED sha256 (:data:`SWAP`, pinned by test to ``read_spec_kakuna.json``). Round k >= 1 is
  the archive copy: every file re-hashed against ``finals.json``, then :func:`record_problems`.
* :func:`record_problems` is the part of PREREG §11's VOID list a COPY'S OWN RECORD can show: the training pin on
  every ``pin_history`` entry, the lever (``ent_coef`` 0.0 in ``metadata.json`` and its ``cli_args``,
  ``magnet_kl_coef`` 0.05 with ``magnet_refresh_steps`` 2,000,000 in ``model_config.json``, the magnet sidecar), the
  right parent (``lineage.fork_parent.sha256`` = the lineage's banked swap final), the right round (the step is at or
  past the round's target and less than one round past it). What only the RUN DIR shows (the exit code, the newest
  checkpoint, K9(b), the launcher log's pin, the pool-seed check, ``main.dose``, ``magnet/refreshes``) stays the
  chain's own check after each launch (PREREG §16 step 5).

    python -m main.x72.finals archive --round K     # the chain's copy step, after round K's three launches pass §11
    python -m main.x72.finals verify --round K      # re-hash and re-judge the round's three copies; exit 3 on a problem

**One code, a parameter set a registration.** Every function takes a :class:`main.x72.lineage_spec.LineageSpec`
(``spec=``; the default is X72's, :func:`x72_spec`, built from this module's tables at each call). X74 (``python -m
main.x74.finals``) is the same code under :func:`main.x74.spec.x74_spec`: its round 0 is X72's round-4 ARCHIVE COPIES
(re-verified by X72's own record and ``finals.json``) at the sha256 X74's PREREG §2 names, its parents are those
files, and its ``finals.json`` is X72's schema. X76 (``python -m main.x76.finals``, :func:`main.x76.spec.x76_spec`)
is X74's round-4 archive copies carried the same way, and X77 (``python -m main.x77.finals``,
:func:`main.x77.spec.x77_spec`) X76's round-8 ones. The rounds a registration has are its spec's (``max_rounds``:
4 for X72 and X74, 8 for X76 and X77), and a spec that names a ``trunk_precision`` (X76, X77: ``fp32``) adds that
to :func:`record_problems`.

STDLIB ONLY (it sits under the cross's plan, which must not open a CUDA context).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from main.x72.lineage_spec import LineageSpec
from utils.hashing import sha256_file
from utils.paths import main_models_dir

PREREG = "designs/research_state/measurements/x72_swap_plateau_2026-11-25/PREREG.md"
RULE_FILE = "designs/research_state/measurements/x72_swap_plateau_2026-11-25/x72_rule.py"
#: the h2h label of the round cross [PREREG §5] and the archive dir under the gen3ai archive [PREREG §3]
LABEL = "x72_swap_plateau"
ARCHIVE_SUBDIR = "x72_swap_plateau"
#: the three lineages' seeds, in lineage order [PREREG §3]
SEEDS = (7341, 7342, 7343)
RUN_FMT = "rb_x72_swapplat_s{seed}"
#: lineage seed -> (the banked swap run it forks, the REGISTERED sha256 of that run's final_model.zip)
#: [read_spec_kakuna.json models.s0_s732N.ref]
SWAP: Dict[int, tuple] = {
    7341: ("rb_x35_ce3dswap_s7321", "c068bb1a0df29afe3ebdaba4e15452c42df76020f02e1d48871ba68216100cb7"),
    7342: ("rb_x35_ce3dswap_s7322", "f1306f8dc3c62a4660db1fccc1e2ab9c96a08bc7895304160cb989329fc8aaff"),
    7343: ("rb_x35_ce3dswap_s7323", "7eee05c7cc06502284f8373001d47975c0f2c2cd0430e224a2b590ecf7c647dd"),
}
#: the eight banked C0 finals (P* + 20M at the production recipe): seed -> the REGISTERED sha256 of
#: ``rb_x35_c0_s<seed>/final_model.zip`` [read_spec_kakuna.json models.c0_s<seed>.ref]
C0_RUN_FMT = "rb_x35_c0_s{seed}"
C0: Dict[int, str] = {
    3501: "09a6a2df48509a59fd9aefe6d20d9722aad6717f1730c6dfd75274446b283303",
    3502: "7e9a9890e2b397de6d8b87588c597d7f53e39b84efd3d1080305f77dbf22feec",
    3503: "99096be8eccfc1cef4268ab4d6de15063a386cda475e72340212fdbf3a1b7e26",
    3504: "26835480f06840020880b3dd0e4de0558d9677ff1529360b99994dcf1dfa5fae",
    3505: "bb10cd96b4c5f7e79fcc8256884685053c2ac3c142f6a14c996f809e0b2626a0",
    3506: "21409eee22839b3c6040c43b7b58d7886c49569d6dd288353beb36ec7976b560",
    3507: "455f73c8d2bd570bf3eca176e3e3953a9b9ac5c059ec35a9a40169a4da1687af",
    3508: "8db0a96e55b751fdfac18bc7fe2cbabf5dd5ce7eddd7560f04bea3fa41fb262e",
}
#: the training pin of every launch of every round [PREREG §3]
TRAIN_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
#: round 1's start = the banked swap forks' target; a round's target is this + 20M a round [PREREG §3's table]
ROUND0_TARGET = 300_000_170
ROUND_STEPS = 20_000_000
#: X72's rounds (and the default of a spec that names none: X74's); a registration's own are its spec's ``max_rounds``
MAX_ROUNDS = 4
#: the four files a copy holds [PREREG §3]
FILES = ("final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json")
MANIFEST = "finals.json"
SCHEMA = "x72_finals_v1"
#: the lever as the record must show it [PREREG §11]
ENT_COEF = 0.0
MAGNET_KL_COEF = 0.05
MAGNET_REFRESH_STEPS = 2_000_000


def x72_spec() -> LineageSpec:
    """X72's parameter set, built from this module's tables at each call (a test's stand-in table is seen)."""
    return LineageSpec(name="X72", tag="x72", prereg=PREREG, rule_file=RULE_FILE, seeds=SEEDS, run_fmt=RUN_FMT,
                       parents=SWAP, round0_target=ROUND0_TARGET, archive_subdir=ARCHIVE_SUBDIR, label=LABEL,
                       round0_from=None, end_crosses=True, c0_beside=True, max_rounds=MAX_ROUNDS)


def _spec(spec: Optional[LineageSpec]) -> LineageSpec:
    return spec if spec is not None else x72_spec()


class FinalsError(ValueError):
    """A final that is missing, moved, or not what the registration says it is: a refusal, never a guess."""


@dataclass(frozen=True)
class Final:
    round: int
    seed: int
    run: str          # the run the file is a final of (round 0: the banked swap run)
    path: str         # the final_model.zip a cross or read plays
    sha256: str
    step: int
    source: str       # "banked" (round 0, the run archive) or "archive" (an archive copy; X74's round 0 too)


def run_name(seed: int, *, spec: Optional[LineageSpec] = None) -> str:
    sp = _spec(spec)
    if seed not in sp.seeds:
        raise FinalsError(f"seed {seed} is not an {sp.name} lineage ({list(sp.seeds)})")
    return sp.run_name(seed)


def check_round(k: int, *, lo: int = 0, spec: Optional[LineageSpec] = None) -> int:
    """``k`` if it is a round of the registration (``lo``..its spec's ``max_rounds``), else :class:`FinalsError`."""
    hi = _spec(spec).max_rounds
    if isinstance(k, bool) or not isinstance(k, int) or not lo <= k <= hi:
        raise FinalsError(f"round {k!r} is not one of {lo}..{hi}")
    return k


def target(k: int, *, spec: Optional[LineageSpec] = None) -> int:
    """The registered target step of round ``k`` (round 0: X72's banked swap forks' own target; X74's: X72's
    round 4's; X76's: X74's round 4's; X77's: X76's round 8's)."""
    sp = _spec(spec)
    return sp.round0_target + check_round(k, spec=sp) * ROUND_STEPS


def archive_root(*, spec: Optional[LineageSpec] = None) -> Path:
    return _spec(spec).archive_root()


def copy_dir(k: int, seed: int, root: Optional[Path] = None, *, spec: Optional[LineageSpec] = None) -> Path:
    return Path(root or archive_root(spec=spec)) / f"r{check_round(k, lo=1, spec=spec)}" / run_name(seed, spec=spec)


def _models(models_dir: Optional[Path]) -> Path:
    m = Path(models_dir) if models_dir is not None else main_models_dir()
    if m is None or not Path(m).is_dir():
        raise FinalsError("no run archive (models/) to read from: set $GEN3AI_MODELS_DIR or pass --models-dir")
    return Path(m)


def _json(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FinalsError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise FinalsError(f"{path}: not a JSON object")
    return doc


def _step(md: Dict[str, Any], where: Path) -> int:
    s = md.get("num_timesteps")
    if isinstance(s, bool) or not isinstance(s, int):
        raise FinalsError(f"{where}: metadata.json holds no integer num_timesteps ({s!r})")
    return s


def _dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def record_problems(d: Path, k: int, seed: int, *, spec: Optional[LineageSpec] = None) -> List[str]:
    """Why the four files in ``d`` are NOT a round-``k`` final of lineage ``seed`` by their own record (module
    docstring; PREREG §11). ``[]`` = they are."""
    sp = _spec(spec)
    check_round(k, lo=1, spec=sp)
    run, d = run_name(seed, spec=sp), Path(d)
    missing = [f for f in FILES if not (d / f).is_file() or (d / f).stat().st_size == 0]
    if missing:
        return [f"{run} r{k}: missing or empty {', '.join(missing)} in {d}"]
    try:
        md, cfg = _json(d / "metadata.json"), _json(d / "model_config.json")
        step = _step(md, d)
    except FinalsError as exc:
        return [str(exc)]
    probs: List[str] = []
    lo = target(k, spec=sp)
    if not lo <= step < lo + ROUND_STEPS:
        probs.append(f"{run} r{k}: final at {step:,}, not in [{lo:,}, {lo + ROUND_STEPS:,}) (the round's target and "
                     f"one round past it)")
    hist = md.get("pin_history")
    pins = [e.get("git_hash") if isinstance(e, dict) else None for e in hist] if isinstance(hist, list) else []
    if not pins or any(p != TRAIN_PIN for p in pins):
        probs.append(f"{run} r{k}: pin_history names {pins or 'nothing'}, not only the training pin {TRAIN_PIN[:8]}")
    cli = _dict(md.get("cli_args"))
    for name, got in (("metadata.json ent_coef", md.get("ent_coef")), ("cli_args.ent_coef", cli.get("ent_coef"))):
        if isinstance(got, bool) or not isinstance(got, (int, float)) or float(got) != ENT_COEF:
            probs.append(f"{run} r{k}: {name} is {got!r}, not {ENT_COEF} (half of the lever)")
    if cfg.get("magnet_kl_coef") != MAGNET_KL_COEF or cfg.get("magnet_refresh_steps") != MAGNET_REFRESH_STEPS:
        probs.append(f"{run} r{k}: model_config.json magnet_kl_coef {cfg.get('magnet_kl_coef')!r} / "
                     f"magnet_refresh_steps {cfg.get('magnet_refresh_steps')!r}, not {MAGNET_KL_COEF} / "
                     f"{MAGNET_REFRESH_STEPS:,} (half of the lever)")
    if sp.trunk_precision is not None:
        for name, got in (("model_config.json trunk_precision", cfg.get("trunk_precision")),
                          ("cli_args.trunk_precision", cli.get("trunk_precision"))):
            if got != sp.trunk_precision:
                probs.append(f"{run} r{k}: {name} is {got!r}, not {sp.trunk_precision!r} (every {sp.name} launch "
                             f"types it)")
    parent, (prun, psha) = _dict(_dict(md.get("lineage")).get("fork_parent")), sp.parents[seed]
    if parent.get("sha256") != psha:
        probs.append(f"{run} r{k}: lineage.fork_parent.sha256 is {str(parent.get('sha256'))[:12]}, not the banked "
                     f"final of {prun} ({psha[:12]}): the wrong parent")
    for name, want in (("seed", seed), ("run_name", run)):
        if cli.get(name) is not None and cli.get(name) != want:
            probs.append(f"{run} r{k}: cli_args.{name} is {cli.get(name)!r}, not {want!r}")
    return probs


def _hashes(d: Path) -> Dict[str, Dict[str, Any]]:
    return {f: {"sha256": sha256_file(d / f), "bytes": (d / f).stat().st_size} for f in FILES}


def _banked(seed: int, run: str, want: str, models_dir: Optional[Path]) -> Final:
    """A banked final in the run archive, at its registered sha256 (its run dir is only read)."""
    d = _models(models_dir) / run
    z = d / "final_model.zip"
    if not z.is_file():
        raise FinalsError(f"{run}: no final_model.zip under {d.parent}")
    got = sha256_file(z)
    if got != want:
        raise FinalsError(f"{run}: final_model.zip has sha256 {got[:12]}, not the registered {want[:12]} "
                          f"(the banked file moved)")
    return Final(0, seed, run, str(z), got, _step(_json(d / "metadata.json"), d), "banked")


def _round0(seed: int, sp: LineageSpec, models_dir: Optional[Path]) -> Final:
    """Round 0 of lineage ``seed``: the parent's final at its REGISTERED sha256, from the run archive (X72) or as
    another registration's verified archive copy (X74: X72's round 4, through X72's own ``finals.json`` and record;
    X76: X74's round 4, through X74's; X77: X76's round 8, through X76's)."""
    prun, psha = sp.parents[seed]
    if sp.round0_from is None:
        return _banked(seed, prun, psha, models_dir)
    up_fn, up_k = sp.round0_from
    up = up_fn()
    up_seed = [s for s in up.seeds if up.run_name(s) == prun]
    if len(up_seed) != 1:
        raise FinalsError(f"{sp.name} lineage {seed}: its round 0 {prun} is not one {up.name} lineage")
    f = load_final(up_k, up_seed[0], models_dir=models_dir, spec=up)
    if f.sha256 != psha:
        raise FinalsError(f"{sp.run_name(seed)} r0: {up.name}'s round-{up_k} copy {f.path} has sha256 {f.sha256[:12]}, "
                          f"not the {psha[:12]} {sp.name}'s registration names")
    return Final(0, seed, f.run, f.path, f.sha256, f.step, f.source)


def load_final(k: int, seed: int, *, root: Optional[Path] = None, models_dir: Optional[Path] = None,
               spec: Optional[LineageSpec] = None) -> Final:
    """The final of lineage ``seed`` after round ``k``, VERIFIED (module docstring), or :class:`FinalsError`."""
    sp = _spec(spec)
    check_round(k, spec=sp)
    run = run_name(seed, spec=sp)
    if k == 0:
        return _round0(seed, sp, models_dir)
    d = copy_dir(k, seed, root, spec=sp)
    if not (d / MANIFEST).is_file():
        raise FinalsError(f"{run} r{k}: no {MANIFEST} in {d} (the round is not archived: "
                          f"python -m {sp.module('finals')} archive --round {k})")
    man = _json(d / MANIFEST)
    ident = {"schema": SCHEMA, "round": k, "seed": seed, "run": run}
    off = {f: man.get(f) for f, v in ident.items() if man.get(f) != v}
    if off:
        raise FinalsError(f"{d / MANIFEST}: names {off}, not {ident}")
    missing = [f for f in FILES if not (d / f).is_file()]
    if missing:
        raise FinalsError(f"{run} r{k}: {', '.join(missing)} missing from {d}")
    files = _dict(man.get("files"))
    now = _hashes(d)
    moved = [f for f in FILES if not isinstance(files.get(f), dict) or files[f].get("sha256") != now[f]["sha256"]]
    if moved:
        raise FinalsError(f"{run} r{k}: {', '.join(moved)} in {d} no longer match(es) {MANIFEST}'s sha256")
    probs = record_problems(d, k, seed, spec=sp)
    step = _step(_json(d / "metadata.json"), d)
    if man.get("step") != step:
        probs.append(f"{run} r{k}: {MANIFEST} records step {man.get('step')!r}, metadata.json {step:,}")
    if probs:
        raise FinalsError("; ".join(probs))
    return Final(k, seed, run, str(d / "final_model.zip"), now["final_model.zip"]["sha256"], step, "archive")


def load_round(k: int, *, root: Optional[Path] = None, models_dir: Optional[Path] = None,
               spec: Optional[LineageSpec] = None) -> List[Final]:
    """The three finals of round ``k`` in lineage order; every problem of every lineage in ONE refusal."""
    sp = _spec(spec)
    out, probs = [], []
    for seed in sp.seeds:
        try:
            out.append(load_final(k, seed, root=root, models_dir=models_dir, spec=sp))
        except FinalsError as exc:
            probs.append(str(exc))
    if probs:
        raise FinalsError("; ".join(probs))
    return out


def load_c0(*, models_dir: Optional[Path] = None) -> List[Final]:
    """The eight banked C0 finals in seed order, VERIFIED; every problem of every file in ONE refusal."""
    out, probs = [], []
    for seed, want in C0.items():
        try:
            out.append(_banked(seed, C0_RUN_FMT.format(seed=seed), want, models_dir))
        except FinalsError as exc:
            probs.append(str(exc))
    if probs:
        raise FinalsError("; ".join(probs))
    return out


def _copy_one(src: Path, dst: Path, want: str) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    try:
        shutil.copyfile(src, tmp)
        got = sha256_file(tmp)
        if got != want or sha256_file(src) != want:
            raise FinalsError(f"{src}: changed while it was copied (sha256 {want[:12]} before, {got[:12]} in the "
                              f"copy): is the run still writing? nothing was archived for this file")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def archive(k: int, *, root: Optional[Path] = None, models_dir: Optional[Path] = None,
            now: Optional[_dt.datetime] = None, spec: Optional[LineageSpec] = None) -> List[Final]:
    """Copy round ``k``'s three finals from their run dirs to the archive and record their sha256 (PREREG §3; §16
    step 6). The run dirs are only read. Every lineage's source is judged (:func:`record_problems`) BEFORE any file
    is copied; a copy that exists with other bytes is a refusal, one with the same bytes is left as it is."""
    sp = _spec(spec)
    check_round(k, lo=1, spec=sp)
    models = _models(models_dir)
    plans, probs = [], []
    for seed in sp.seeds:
        src, dst = models / run_name(seed, spec=sp), copy_dir(k, seed, root, spec=sp)
        p = record_problems(src, k, seed, spec=sp)
        if p:
            probs += p
            continue
        before = _hashes(src)
        if (dst / MANIFEST).is_file():
            had = _json(dst / MANIFEST).get("files")
            if had != before:
                probs.append(f"{run_name(seed, spec=sp)} r{k}: {dst} already holds a copy with OTHER bytes than {src} "
                             f"(an archive copy is never overwritten)")
                continue
        plans.append((seed, src, dst, before))
    if probs:
        raise FinalsError("; ".join(probs))
    stamp = (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")
    for seed, src, dst, before in plans:
        if (dst / MANIFEST).is_file():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            _copy_one(src / f, dst / f, before[f]["sha256"])
        man = {"schema": SCHEMA, "round": k, "seed": seed, "run": run_name(seed, spec=sp),
               "step": _step(_json(dst / "metadata.json"), dst), "source_dir": str(src), "archived_at": stamp,
               "files": before}
        tmp = dst / f".{MANIFEST}.tmp-{os.getpid()}"
        tmp.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, dst / MANIFEST)
    return load_round(k, root=root, models_dir=models, spec=sp)


def main(argv: Optional[Sequence[str]] = None, *, spec: Optional[LineageSpec] = None) -> int:
    sp = _spec(spec)
    ap = argparse.ArgumentParser(prog=f"python -m {sp.module('finals')}", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    zero = "the banked swap finals" if sp.round0_from is None else "the parents' archive copies"
    for name, text in (("archive", "copy round K's three finals to the archive and record their sha256"),
                       ("verify", f"re-hash and re-judge round K's three finals (0 = {zero})")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--round", type=int, required=True)
        p.add_argument("--archive-root", default=None, help=f"default: <gen3ai archive>/{sp.archive_subdir}/finals")
        p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
    a = ap.parse_args(argv)
    root = Path(a.archive_root) if a.archive_root else None
    models = Path(a.models_dir) if a.models_dir else None
    try:
        got = (archive if a.cmd == "archive" else load_round)(a.round, root=root, models_dir=models, spec=sp)
    except FinalsError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps([asdict(f) for f in got], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
