"""H1 OPP-T, Amendment 2: what a second schedule seed meets in ONE ledger root, asked of the PLAY PIN's own code.

Run with the ``src`` of a clean checkout at the play pin ``15136b61`` first on ``PYTHONPATH`` (the checkout the cross
is played from), in a CPU lane; it writes a scratch ledger under the system temp directory and plays no game:

    cd <checkout at 15136b61> && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES="" \
        <main>/scripts/ops/cpu_lane.sh python <this file>

It answers, by execution, the four things the amendment rests on:

1. a batch's game seeds differ with the schedule seed (``main.h2h.play.cycle_seed``), for one pair of files;
2. a ledger's SEED BLOCK names the schedule seed, so seed-1 rows of files that hold seed-0 rows in the same root
   are new games and are not refused as a replay;
3. a batch's CLAIM (the unit the play tool skips as "already recorded") names NO seed, so seed-0 rows under the
   same request would stand in for seed-1 batches;
4. and two refusals come before that can happen: a request re-opened on another schedule seed
   (``RequestSpecError``), and a family re-registered with another rule text (the CLI exits 1).

The third refusal, the cross tool's own row check, is ``main.refcal.cross_test``'s (HEAD's code, not the pin's).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S
from agents.training.eval_ledger import testkit as T
from main.h2h import play as PL

PROTOCOL = "gen3_eval_protocol_v1_h2h"


def main() -> int:
    ok = True

    def say(n: int, what: str, good: bool) -> None:
        nonlocal ok
        ok = ok and good
        print(f"{n} {'OK  ' if good else 'FAIL'} {what}")

    a, b = "a" * 64, "b" * 64
    key = "h2h:stand-in"                                 # the tool's key is a digest of the two files' sha256
    seeds = [PL.cycle_seed(s, key, 0) for s in (0, 1, 2)]
    say(1, f"cycle_seed(schedule seed, key, batch 0) at seeds 0, 1, 2 gives three different bases: {seeds}",
        len(set(seeds)) == 3)

    root = tempfile.mkdtemp(prefix="h1_seed_check_")
    w = L.LedgerWriter(root, producer="h2h")
    w.register_family("fam_h2h", decision_kind="ab_verdict", protocol=PROTOCOL, commit="c", rule="rule text")
    req = w.open_request("req_leg", kind="ab_cell", purpose="ab", family="fam_h2h", protocol=PROTOCOL,
                         spec=PL.edge_spec(500, 0))
    row = T.make_row(w.next_row_id(), request=req, batch=0, pc=[0, 0, 500, 0, 0], p=a, o=b, purpose="ab",
                     schedule_key=key)
    sk0 = S.seed_key(row)
    row["seed"]["schedule_seed"], row["seed"]["cycle_seed"] = 1, seeds[1]
    sk1 = S.seed_key(row)
    say(2, f"the seed block names the schedule seed (field 5: {sk0[5]} / {sk1[5]}) and the batch's base: two seeds, "
           f"two blocks", sk0 != sk1 and (sk0[5], sk1[5]) == (0, 1))
    bk = S.batch_key(row)
    say(3, f"the claim's unit is (request, batch, player, opponent, regime) = {len(bk) - 1} fields and names no seed",
        bk[1:3] == ("req_leg", 0) and len(bk) == 6)
    try:
        w.open_request("req_leg", kind="ab_cell", purpose="ab", family="fam_h2h", protocol=PROTOCOL,
                       spec=PL.edge_spec(500, 1))
        refused = False
    except L.RequestSpecError:
        refused = True
    say(4, f"a request opened on schedule seed 0 (spec {req['spec']}) refuses a re-open on seed 1 (RequestSpecError)",
        refused)
    w.close()
    rc = subprocess.run([sys.executable, "-m", "main.eval_ledger", "family-register", "--root", root, "--id",
                         "fam_h2h", "--decision-kind", "ab_verdict", "--rule", "rule text, schedule seed 1",
                         "--protocol", PROTOCOL, "--commit", "c"], capture_output=True, text=True).returncode
    say(5, f"`main.eval_ledger family-register` with another rule text for a registered family exits {rc}", rc == 1)
    print("SEED CHECK " + ("PASS" if ok else "FAIL") + " at the play pin's code")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
