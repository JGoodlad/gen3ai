"""Amendment 4's CPU check (PREREG §14): resume_guard on the REAL runs and on mutated copies, the look's guard path at every
100M-look step, the cross-run guards, and the REPORTED wide cross's per-run guards. Prints guard verdicts and problem lines
only: no result, eval row, trace or ledger row is opened.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=<main>/src python amendment4_check.py <scratch dir> > amendment4_check.log

A copy is a folder of symlinks to the real run's entries, with metadata.json and model_config.json copied and then changed;
nothing under models/ is written.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain1_look as PL
import plain1_rule as RULE
import resume_guard as RG

from main.b1 import arms as A
from main.b1 import fresh as F
from main.b1 import fresh_rule as FR
from main.b1 import look as K

M = 1_000_000
PIN_DIR = Path("/home/goodlad/dev/gen3ai-worktrees/b1_look_pin")   # launch_driver.sh PIN_DIR
RESULTS = []


def line(ok, what, probs=()):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {what}")
    for p in probs:
        print(f"          {p}")


def farm(real: Path, root: Path) -> Path:
    d = root / real.name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for e in real.iterdir():
        if e.name in ("metadata.json", "model_config.json"):
            shutil.copy2(e, d / e.name)
        else:
            (d / e.name).symlink_to(e)
    return d


def edit(path: Path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d, indent=1))


def main(scratch: str) -> int:
    PL.memoise_rows()
    root = Path(scratch).resolve()
    models, spec = F._models(), F.load_arm(RG.ARM)
    resolver = F.pin_tree_resolver(PIN_DIR, spec.pin)
    lc = F.lever_check(spec, resolver)
    line(lc["ok"], "the lever check at the pin", lc["problems"])
    g = RG.plain1_guard(spec, lc)
    _, r1 = F.find_run(spec, "rb_plain1_s5301")
    s1 = models / r1.run
    print(f"      s5301's last process: {RG.last_process(s1)}")

    print("== the driver's guard (resume_guard.py check-run, as launch_driver.sh calls it)")
    env = dict(os.environ, PYTHONPATH=os.environ.get("PYTHONPATH", ""))
    for run, step in (("rb_plain1_s5301", 100 * M), ("rb_plain1_s5302", 50 * M), ("rb_plain1_s5303", 50 * M)):
        p = subprocess.run([sys.executable, str(HERE / "resume_guard.py"), "check-run", "--run", run, "--pin-tree", str(PIN_DIR),
                            "--step", str(step)], capture_output=True, text=True, env=env, check=False)
        try:
            doc = json.loads(p.stdout)
        except ValueError:
            doc = {"problems": [p.stderr.strip()[-300:]]}
        line(p.returncode == 0 and doc.get("ok") is True, f"{run} at {step:,}: exit {p.returncode}, problems {doc.get('problems')}"
             f"{', exempt ' + str(doc.get('resume_exempt')) if doc.get('resume_exempt') else ''}")
    p = subprocess.run([sys.executable, "-m", "main.b1.fresh", "check-run", "--arm", str(RG.ARM), "--run", "rb_plain1_s5301",
                        "--pin-tree", str(PIN_DIR), "--step", str(100 * M)], capture_output=True, text=True, env=env, check=False)
    kit = json.loads(p.stdout).get("problems") if p.stdout.strip() else [p.stderr.strip()[-300:]]
    line(p.returncode == 3 and len(kit) == 2 and all(k in " ".join(kit) for k in RG.EXEMPT),
         f"the kit's own check-run on s5301 at 100M still refuses on exactly the two keys (exit {p.returncode})", kit)

    print("== mutated copies of s5301 at 100M (each must FAIL, for its own reason)")
    first_other = next(k for k in sorted(lc["expected"][r1.run]) if k not in RG.EXEMPT)

    def other(d):
        v = d["cli_args"].get(first_other)
        d["cli_args"][first_other] = (not v) if isinstance(v, bool) else ("__changed__" if not isinstance(v, (int, float)) else v + 1)

    cases = (
        ("model_config.json damage_matrices_outgoing True", "model_config.json",
         lambda d: d.__setitem__("damage_matrices_outgoing", True), "damage_matrices_outgoing"),
        ("model_config.json damage_matrices_incoming missing", "model_config.json",
         lambda d: d.pop("damage_matrices_incoming"), "damage_matrices_incoming"),
        ("model_config.json missing", None, None, "model_config.json cannot be read"),
        (f"another expected key changed (cli_args.{first_other})", "metadata.json", other, f"cli_args.{first_other}"),
        ("--damage-matrices off dropped from original_command", "metadata.json",
         lambda d: d.__setitem__("original_command", d["original_command"].replace(" --damage-matrices off", "")), "--damage-matrices off"),
        ("--allow-nonproduction-arch dropped from original_command", "metadata.json",
         lambda d: d.__setitem__("original_command", d["original_command"].replace(" --allow-nonproduction-arch", "")),
         "--allow-nonproduction-arch"),
    )
    for what, fname, fn, want in cases:
        d = farm(s1, root / "copies")
        if fname is None:
            (d / "model_config.json").unlink()
        else:
            edit(d / fname, fn)
        probs, _ = g(FR.FRESH, d, r1, 100 * M)
        line(bool(probs) and any(want in p for p in probs), f"{what}: refused", probs)

    print("== s5302 and s5303 at 50M (last process a restart: the kit's guard, unchanged)")
    for name in ("rb_plain1_s5302", "rb_plain1_s5303"):
        _, r = F.find_run(spec, name)
        probs, _ = g(FR.FRESH, models / name, r, 50 * M)
        line(not probs, f"{name} at 50M (last process {RG.last_process(models / name)})", probs)
    _, r2 = F.find_run(spec, "rb_plain1_s5302")
    d = farm(models / r2.run, root / "copies")
    edit(d / "metadata.json", lambda x: x["cli_args"].__setitem__("damage_matrices", None))
    probs, _ = g(FR.FRESH, d, r2, 50 * M)
    line(any("cli_args.damage_matrices None" in p for p in probs),
         f"a non-resumed copy of s5302 with damage_matrices None still fails (last process {RG.last_process(d)})", probs)

    print("== the look's guard path on s5301 at every 100M-look step (RULE.POINTS and RULE.LEVELS, and 100M)")
    steps = sorted({*RULE.POINTS["100M"], *RULE.LEVELS["100M"], 100})
    facts1 = None
    for m in steps:
        probs, f = g(FR.FRESH, s1, r1, m * M)
        line(not probs, f"s5301 at {m}M (checkpoint {Path(f.get('checkpoint', '?')).name})", probs)
        if m == 100:
            facts1 = f

    print("== the cross-run guards: s5301 (resumed) against the three banked runs")
    banked = []
    for r in F.banked_runs(spec, None):
        probs, f = g(FR.BANKED, models / r.run, r, 100 * M)
        line(not probs, f"{r.run} (banked) at 100M: the kit's guard (last process {K.process_kind(f.get('_cli') or {})})", probs)
        banked.append(dict(f, run=r.run, seed=r.seed))
    cp = F.cross_problems(spec, {FR.FRESH: [dict(facts1, run=r1.run, seed=r1.seed)], FR.BANKED: banked})
    line(not cp, "cross_problems(s5301; the three banked runs)", cp)

    print("== REPORTED, never holds a look: the wide cross's per-run guards on BOUNDARY-1's W at 100M")
    levers = {k: F._json(v) for k, v in resolver([A.build_argv(PL.WIDE[0], A.SEEDS[PL.WIDE[0]][0], spec.pin, PL.STEP["50M"])])[0].items()
              if k in K.CONFIG_KEYS}
    for s in A.SEEDS[PL.WIDE[0]]:
        name = A.run_name(PL.WIDE[0], s)
        probs, _ = K.check_run(models / name, PL.WIDE[1], s, spec.pin, 100 * M, levers)
        print(f"      {'OK  ' if not probs else 'REFUSED'} {name} at 100M" + "".join(f"\n          {p}" for p in probs))

    print("UNREHEARSED here (needs s5302 and s5303 at 100M): F.plan's three-run steps cross with the B1 look identity at 100M, "
          "the per-step pair docs for s5302/s5303, the checkpoint sha256 uniqueness, gpu_time_rho and equal games at 100M.")
    print(f"{sum(RESULTS)} of {len(RESULTS)} PASS")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
