"""AVG's second engine, part two: the LAST n cells of one leg, last cell first, into the leg's own request. One play-many
through main.refcal's own plan, family rule, argv, venue wrapper and pin env; no read, no score.
    engine2_tail.py <registration> <leg> <n> <work dir> <ledger root> <cpus> [rehearsal pairs]"""
import json, subprocess, sys
from pathlib import Path
from main.refcal import cross as C
from main.x73 import cross as X73
reg, leg, n, work, root, cpus = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
reh = int(sys.argv[7]) if len(sys.argv) > 7 else None
pin = Path("/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61")
assert not X73._pin_problems(pin, subprocess.run)
cells, shas = C.plan(leg, rehearsal_pairs=reh, registration=reg)
work.mkdir(parents=True, exist_ok=True)
(work / "cells_plan.json").write_text(json.dumps(cells[::-1][:n], indent=1))
env = X73._pin_env(pin, cpu=True)
with open(work / "run.log", "a") as lf:
    r = subprocess.run([sys.executable, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                        "--decision-kind", "ab_verdict", "--rule", C.family_rule(shas), "--protocol", C.PROTOCOL, "--commit",
                        C.PLAY_PIN], cwd=pin, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(3)
    C.venue_check(shas, "cpu", root)
    sys.exit(subprocess.run(X73.venue_argv(C.play_argv(sys.executable, work, shas, "cpu", root), "cpu", cpus), cwd=pin, env=env,
                            stdout=lf, stderr=subprocess.STDOUT).returncode)
