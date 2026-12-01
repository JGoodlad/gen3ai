"""X35-A3′'s CHAIN ITEMS (the A3 PREREG's §15.12 item 2): ``a3prime/chain_items_a3p.json``, the nine draft arm items
for the Training session's window chain, and the transcripts banked with them (the plan, the kit's checks, the
stand-in dry run, the dated build note). The kit arms themselves are ``a3p_test.py``'s. Nothing here launches.
"""
from __future__ import annotations

import json

from main.ops.arm_chain import spec as chain_spec
from main.x35 import a3p as A
from main.x35 import batch as B
from main.x35 import kit as K
from main.x35.a3p_test import DIR, MODELS, ORDER, SIDE_PIN, _doc


def test_the_build_is_banked_beside_the_registration_and_holds_no_go():
    for name in ("chain_items_a3p.json", "kit_checks_a3p.txt", "arm_chain_plan_a3p.txt",
                 "dryrun_responder_standin_a1arch.txt", "BUILD_NOTE_2026-12-01.md", "opponents_a3p.json"):
        assert (DIR / name).is_file(), name
    assert not [p.name for p in DIR.rglob("*") if p.name.upper().startswith(("GO", "NO_GO", "VERDICT"))]
    note = (DIR / "BUILD_NOTE_2026-12-01.md").read_text()
    assert "NOT LAUNCHED" in note and "not an amendment" in note and "UNVERIFIED" in note


# ------------------------------------------------------------------------------------------ the draft chain items
def test_the_draft_chain_items_are_the_kits_nine_forks_at_the_pin_in_the_registered_order():
    """``chain_items_a3p.json`` (the Training session's hand-off, §15.12 item 2): nine arm items in §15.8's order,
    each the kit's run at CE3D_PIN, never thinned, the banner §15.3's line (a fork) or §15.9's (a responder)."""
    doc = json.loads((DIR / "chain_items_a3p.json").read_text())
    assert doc["x_pin"]["sha"] == B.CE3D_PIN and doc["x_pin"]["base"] == B.CE3D_MAGNET_PIN
    assert doc["x_pin"]["base_base"] == SIDE_PIN
    assert "GO" not in doc and "go" not in doc and "NO GO" in doc["x_what"]
    assert "TARGET-PLACEHOLDER" in doc["x_a3p_boundary"] and "zero placeholders left" in doc["x_a3p_boundary"]
    assert "python -m main.x35.a3p hash-check" in doc["x_go_checks"] and "owed before the READ" in doc["x_read"]
    items = doc["items"]
    assert [(i["arm"], i["seed"]) for i in items] == ORDER == [f for _, forks in B.A3P_STAGES for f in forks]
    for n, it in enumerate(items):
        parsed = chain_spec._arm(it, f"items[{n}]")                 # the chain file's own loader takes the item
        assert (parsed.arm, parsed.seed, parsed.pin) == (it["arm"], it["seed"], B.CE3D_PIN)
        assert (parsed.throughput.min_steps_per_s, parsed.throughput.within_min) == (1000.0, 60.0)
        assert it["kind"] == "arm" and it["run"] == K.run_name(it["arm"], it["seed"])
        assert it["thin"] == "none" and "thin: none" in it["thin_reason"] and it["flags"] == ["--thinning"]
        assert it["on_void"] == "stop" and it["on_throughput_fail"] == "page" and "verify" not in it
        assert it["go_by"].startswith("<orchestrator, date>") and it["banner"]["within_min"] == 30
        b = it["banner"]
        assert not any(v in b["expect"] for v in b["void"])
        if it["arm"] == "a3p":
            assert b["expect"] == A.fork_banner() and it["disk_need_gib"] == 29.0     # the dry run's 28.42, rounded up
            assert b["void"] == ["[EXPLOITER]", "EVAL-ONLY (no --self-play", "[MULTI-SPECIALIST]",
                                 "[StableOpponent] FATAL", "[ModelVersion] FATAL"]     # §15.3's five
            assert "pilots ITS OWN pin" not in b["void"]            # REQUIRED here, VOID in A3's own phase 2
        else:
            assert b["expect"] == A.responder_banner(it["arm"]) and it["disk_need_gib"] == 26.0   # 25.36, rounded up
            assert b["void"][0] == "[STABLE]" and "[MULTI-SPECIALIST]" not in b["void"]
            assert A.target_run(it["arm"]) in it["go_by"] and A.target_run(it["arm"]) in b["expect"]
    allowed = doc["off_main_pins"]
    assert set(allowed) == {i["pin"] for i in items} == {B.CE3D_PIN}
    assert doc["x_pin"]["tag"] in allowed[B.CE3D_PIN]                # the reason names the ref that holds the pin
    assert chain_spec._off_main_pins(doc) == allowed                 # the form the chain file's loader accepts
    assert all("off_main_pins" not in i for i in items)              # chain-level, never an arm field


def test_the_banked_plan_and_kit_checks_say_what_was_executed():
    plan = (DIR / "arm_chain_plan_a3p.txt").read_text()
    main_plan, rest = plan.split("\n# a variant:", 1)
    assert main_plan.count("the kit agrees — FORK of") == 9 and main_plan.rstrip().endswith("PLAN OK\nrc=0")
    assert main_plan.count(f"FORK of {MODELS}/rb_x26_s2601, +20,000,000 steps, --steps 300,000,170") == 3
    for e in _doc()["control_finals"]:
        assert main_plan.count(f"FORK of {MODELS}/{e['run']}, +5,000,000 steps, --steps {e['step'] + 5_000_000:,}") == 1
    assert main_plan.count("+5,000,000 steps, --steps 305,000,170; its target has no final yet: the argv is built "
                           "from a declared PLACEHOLDER") == 3
    assert main_plan.count("its argv is NOT run through the pin's parser yet") == 3 and "REFUSED" not in main_plan
    assert "REFUSED: seed 3504 is not registered for a3p ([3501, 3502, 3503])" in rest
    assert "REFUSED: seed 7111 is not registered for a3pr_c0s3501 ([7113])" in rest
    assert f"at pin {SIDE_PIN}: main.checkargs --pin exits 3" in rest and "--magnet-kl-coef" in rest
    assert rest.count(f"at pin {B.CE3D_PIN}: is not an ancestor of origin/main, and the chain file's off_main_pins "
                      f"does not name it") == 1
    assert rest.count("PLAN REFUSED") == 4 and rest.count("rc=1") == 4          # the four variants, nothing else
    checks = (DIR / "kit_checks_a3p.txt").read_text()
    for arm, seed in ORDER:
        name = "A3P" if arm == "a3p" else "A3PR"
        assert f"ALLOWED: {arm} s{seed}: no unmet condition (stage {name}, {A.TAG} registered" in checks
    assert "PENDING: a3 s3501: phase 2 waits for the phase-1 record phase1_a3.json" in checks
    assert checks.count("IDENTICAL to a3prime/argv_a3p_s") == 3 and checks.count("IDENTICAL to a3prime/argv_a3pr_c0s") == 3
    assert checks.count("launches only at CE3D_PIN 9e97cad5709d, not ") == 2 and "'mode': 'TARGET-PLACEHOLDER'" in checks
    assert "pool-check: PASS" in checks and checks.count("names no team corpus") == 2
    assert "13 file(s) against " in checks and "ALL MATCH" in checks and "NOT ALL MATCH" not in checks
    assert "first-table: FAIL" in checks and "first logged 0.45, not 0.36" in checks   # an A1 fork's log, share 0.5
    standin = (DIR / "dryrun_responder_standin_a1arch.txt").read_text()
    assert "a FORK declares its own seed and matchup: NOT carried from the parent's record — stable_opponents=" in standin
    assert "STAND-IN" in standin and "stays UNVERIFIED" in standin and "rb_x35_a1arch_s3501" in standin
