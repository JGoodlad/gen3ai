"""PREREG §12 Amendment 1: the provenance waiver's checks, on the kit's own functions with synthetic run facts (no run, no game).

    python waiver_check.py            # from MAIN (or a worktree) with PYTHONPATH=<checkout>/src; prints one line a case, exit 1 on any miss

Positive: the exact registered case is waived, and nothing else. Negative: a third drifting key, a wrong stamp, a second difference in
the two pins' production_config.json, a wrong blob, and a stamp string the kit does not produce all REFUSE; a missing run fact waives
nothing. Through check_sides: every run's fact carries a sha256 with the waiver active, and two equal checkpoints still refuse.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x78_look as L  # noqa: E402

from main.b1 import fresh as F  # noqa: E402
from main.b1 import fresh_rule as FR  # noqa: E402

SPEC = L.load()
ARM = [r for r in SPEC.fresh]
CTL = list(F.banked_runs(SPEC, None))
RESULTS = []


def fact(run, side, stamp, extra=None, ckpt="x.zip"):
    cli = {"run_name": run.run, "seed": run.seed, "model": None, "arch_source": stamp, "recipe_source": stamp, "steps": 50_000_000}
    if side == FR.FRESH:
        cli.update(adv_filter_fraction=0.25, grad_accum_steps=8)
    cli.update(extra or {})
    return {"run": run.run, "seed": run.seed, "checkpoint": ckpt, "torch_version": "2.8.0+cu126", "init_num_threads": 5,
            "_cli": cli, "_true": {"batch_size": 98304, "n_steps": 384}}


def facts(arm_stamp=L.ARM_STAMP, ctl_stamp=L.CONTROL_STAMP, arm_extra=None, drop=None):
    out = {FR.FRESH: [fact(r, FR.FRESH, arm_stamp, arm_extra if r is ARM[0] else None) for r in ARM],
           FR.BANKED: [fact(r, FR.BANKED, ctl_stamp) for r in CTL]}
    if drop:
        for fs in out.values():
            for f in fs:
                if f["run"] == drop:
                    f.pop("_cli")
    return out


def case(name, expect, fn):
    try:
        got = ("ok", fn())
    except L.Refused as e:
        got = ("REFUSED", str(e))
    hit = got[0] == expect[0] and (expect[1] is None or expect[1](got[1]))
    RESULTS.append(hit)
    print(f"{'PASS' if hit else 'MISS'}  {name}: {got[0]}: {str(got[1])[:260]}")


def stamp_strings(probs):
    return [p for p in probs if "['arch_source', 'recipe_source']" in p]


def main():
    W = (30_000_000, 30_000_000)
    real = F.cross_problems(SPEC, facts())
    case("the kit alone refuses the registered case with exactly the three stamp strings", ("ok", lambda r: len(r) == 3),
         lambda: stamp_strings(real) if len(real) == 3 else real)
    case("the registered case is waived: nothing left", ("ok", lambda r: r == []), lambda: L.waived_cross(SPEC, facts(), W))
    case("a third drifting key (lr) still refuses", ("REFUSED", lambda m: "'lr'" in m),
         lambda: L.waived_cross(SPEC, facts(arm_extra={"lr": 1e-4}), W))
    case("a wrong stamp value on an arm run refuses", ("REFUSED", lambda m: "is 'production_config@000000000000'" in m),
         lambda: L.waived_cross(SPEC, facts(arm_stamp="production_config@000000000000"), W))
    case("a wrong stamp value on the control runs refuses", ("REFUSED", lambda m: "not 'production_config@8a9be0753ba9'" in m),
         lambda: L.waived_cross(SPEC, facts(ctl_stamp=L.ARM_STAMP), W))

    def second_diff(pin, path):
        doc = json.loads(L.git_show(pin, path))
        if pin == SPEC.pin:
            doc["recipe"]["fresh"]["clip_range"] = 0.2
        return json.dumps(doc)
    case("a second difference between the pins' production_config.json refuses", ("REFUSED", lambda m: "clip_range" in m),
         lambda: L.waived_cross(SPEC, facts(), W, show=second_diff))
    case("a blob that is not the stamp's refuses", ("REFUSED", lambda m: "not the stamp's" in m),
         lambda: L.waived_cross(SPEC, facts(), W, blob=lambda pin, path: "f" * 40))
    case("a kit that yields only two of the three stamp strings refuses", ("REFUSED", lambda m: "2 of the 3" in m),
         lambda: L.waived_cross(SPEC, facts(), W, kit=lambda s, f: F.cross_problems(s, f)[1:]))
    miss = L.waived_cross(SPEC, facts(drop=ARM[1].run), W)
    case("a run fact without its process waives nothing: the kit's strings stand", ("ok", lambda r: len(stamp_strings(r)) == 2),
         lambda: miss)
    case("the real pins' production_config.json differ in exactly the registered key", ("ok", lambda r: r == L.CONFIG_DIFF),
         lambda: L.config_waiver(SPEC.pin, F.B1_LAUNCH_PIN))

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp)
        for r in ARM + CTL:
            (models / r.run).mkdir()

        def run_with(same):
            for i, r in enumerate(ARM + CTL):
                (models / r.run / "c.zip").write_bytes(b"same" if same and i < 2 else r.run.encode())

            def guard(side, run_dir, run, step):
                f = fact(run, side, L.ARM_STAMP if side == FR.FRESH else L.CONTROL_STAMP, ckpt=str(run_dir / "c.zip"))
                return [], {k: v for k, v in f.items() if k not in ("run", "seed")}
            return F.check_sides(models, SPEC, {}, {FR.FRESH: W[0], FR.BANKED: W[1]}, None, guard=guard,
                                 cross=lambda s, f: L.waived_cross(s, f, W))
        fs, probs = run_with(False)
        case("through check_sides with the waiver: no problem, every run's fact carries a sha256",
             ("ok", lambda r: r[0] == [] and r[1] == 6),
             lambda: (probs, sum(1 for side in fs.values() for f in side if len(f.get("sha256", "")) == 64)))
        fs, probs = run_with(True)
        case("through check_sides with the waiver: two equal checkpoints still refuse",
             ("ok", lambda r: r == ["two runs' checkpoints have the same sha256"]), lambda: probs)
    print(f"{sum(RESULTS)} of {len(RESULTS)} cases as required")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
