"""Amendment 2's check, on the CPU and without a game: `plain1_look.py play` hands its ONE compile cache to every play command,
a resumed `play` of the same look reuses the same folder, and nothing is exported around the driver.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=<main>/src python cache_check.py      # exit 0 = every case PASS (cache_check.log)

`play` runs with the kit's pin check and command list replaced by stubs (two crosses, every panel, a family-register and a play-many
each) and `subprocess.run` replaced by a recorder, so no command runs. That a declared cache passes through gpu_lock.sh and
mem_cap.sh into the play process and fills there was seen live in X78's look (2026-12-26: the three variables in the play process's
environment, 1.2 GB written into the declared folder, no PRIVATE cache after the restart).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain1_look as PL  # noqa: E402

from main.b1 import cross as X  # noqa: E402

KEYS = ("GEN3AI_COMPILE_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
CROSSES = ("gpu_35M", "steps")
results = []


def case(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))


def make_look(work):
    for d in CROSSES:
        (work / d).mkdir(parents=True)
        (work / d / "look.json").write_text(json.dumps({"pin": "0" * 40, "plain1_panels": list(X.PANELS)}))


def run_play(work, fail_at=None):
    """`play` on `work` with stubs; returns (exit code, [(cross, what, env)]). fail_at = (cross, what): that command exits 1."""
    calls = []

    def commands(doc, d, pin_dir, device, **kw):
        return [(p, w, [d.name, w]) for p in X.PANELS for w in ("family-register", "play-many")]

    def recorder(argv, cwd=None, env=None, **kw):
        calls.append((argv[0], argv[1], dict(env)))
        return subprocess.CompletedProcess(argv, 1 if fail_at == (argv[0], argv[1]) else 0)

    saved = (PL.F.tree_problems, PL.F.play_commands, PL.subprocess.run)
    PL.F.tree_problems, PL.F.play_commands, PL.subprocess.run = (lambda *a, **k: []), commands, recorder
    try:
        a = type("A", (), {"work": str(work), "pin_dir": str(work), "ledger": None, "rehearsal_pairs": None, "device": "cuda"})()
        rc = PL.play(a)
    finally:
        PL.F.tree_problems, PL.F.play_commands, PL.subprocess.run = saved
    return rc, calls


def main():
    before = {k: os.environ.get(k) for k in KEYS}
    with tempfile.TemporaryDirectory() as tmp:
        w50, w100 = Path(tmp) / "look_50M", Path(tmp) / "look_100M"
        make_look(w50)
        make_look(w100)
        want = {"GEN3AI_COMPILE_CACHE_DIR": str(w50.resolve() / PL.CACHE_DIR),
                "TORCHINDUCTOR_CACHE_DIR": str(w50.resolve() / PL.CACHE_DIR / "inductor"),
                "TRITON_CACHE_DIR": str(w50.resolve() / PL.CACHE_DIR / "triton")}

        rc1, c1 = run_play(w50, fail_at=("steps", "play-many"))
        n_cmd = 2 * len(X.PANELS)
        case("the first play stops at the injected failure with the HOLD code", rc1 == 4, f"exit {rc1}")
        case("every command of the first play carries the three variables, at the look's own folder",
             len(c1) > 0 and all({k: e.get(k) for k in KEYS} == want for _, _, e in c1), f"{len(c1)} commands")
        case("the kit's other setting is kept: GEN3AI_SHARED_COMPILE_CACHE=0 on every command",
             all(e.get("GEN3AI_SHARED_COMPILE_CACHE") == "0" for _, _, e in c1))
        case("the folder exists after the stop", (w50 / PL.CACHE_DIR).is_dir())
        marker = w50 / PL.CACHE_DIR / "inductor" / "compiled_before_the_stop"
        marker.parent.mkdir(parents=True)
        marker.write_text("x")
        ino = (w50 / PL.CACHE_DIR).stat().st_ino

        rc2, c2 = run_play(w50)
        case("the resumed play finishes", rc2 == 0, f"exit {rc2}")
        case("the resumed play skips the finished cross and replays only the stopped one",
             {x for x, _, _ in c2} == {"steps"} and len(c2) == n_cmd, f"{len(c2)} commands, crosses {sorted({x for x, _, _ in c2})}")
        case("every command of the resumed play carries the SAME folder",
             all({k: e.get(k) for k in KEYS} == want for _, _, e in c2))
        case("the folder is the same directory and what was compiled before the stop is still there",
             (w50 / PL.CACHE_DIR).stat().st_ino == ino and marker.exists())

        _rc3, c3 = run_play(w100)
        other = {e.get("GEN3AI_COMPILE_CACHE_DIR") for _, _, e in c3}
        case("another look gets its own folder (one cache a look)", other == {str(w100.resolve() / PL.CACHE_DIR)}, str(other))
        case("a play of a look holds no cross named after the cache folder",
             all(d.name != PL.CACHE_DIR for d in PL.crosses(w50)))

    case("play exports nothing into its own process (the driver's environment is untouched)",
         {k: os.environ.get(k) for k in KEYS} == before)
    drv = (HERE / "launch_driver.sh").read_text()
    case("launch_driver.sh names none of the three variables (training keeps its own per-run cache)",
         not any(k in drv for k in KEYS))
    print(f"{sum(results)} of {len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
