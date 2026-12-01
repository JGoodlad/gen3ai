"""X35's launch kit (``main.x35.kit``): every argv it builds from a call record EQUALS the staging's validated
stand-in (``checkargs`` / ``launcher --dry-run`` at 9ebda190) flag for flag, the two-phase records refuse what they
must, and the disk pre-check's arithmetic. Synthetic files only; nothing launches."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Union

import pytest

from main.x35 import kit as K
from utils.paths import repo_path

STAGE = repo_path("designs/research_state/measurements/x35_breakers_stage_2026-10-17")
VALIDATED = STAGE / "batch1_validation_803a13e3"   # the 24 argvs validated at 803a13e3 (the toy on the 200M stand-in)
C = "models/rb_x26_s2601/checkpoints"
ARCHIVE_STEPS = {20: 20000043, 40: 40000045, 60: 60000135, 80: 80000111, 100: 100000037, 120: 120000055,
                 140: 140000062, 160: 160000085}


def flags(tokens: List[str]) -> Dict[str, Union[str, bool]]:
    """argparse's view of an argv: flag -> value (a bare flag -> True; a repeated flag -> its last value)."""
    out: Dict[str, Union[str, bool]] = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        assert t.startswith("--"), tokens
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            out[t], i = tokens[i + 1], i + 2
        else:
            out[t], i = True, i + 1
    return out


def standin_call() -> Dict:
    """The stand-in P* (180,000,055) and its archive, in the frozen R file's shape (refpop.freeze)."""
    arch = [{"k": k, "label": f"x26_{n:03d}m", "path": f"{C}/checkpoint_{ARCHIVE_STEPS[n]}_steps.zip",
             "nominal": n * 1_000_000, "step": ARCHIVE_STEPS[n], "sha256": f"sha{n}"}
            for k, n in enumerate(sorted(ARCHIVE_STEPS), start=1)]
    return {"side": "production", "archive": arch,
            "pstar": {"label": "x26_pstar", "path": f"{C}/checkpoint_180000055_steps.zip", "step": 180000055,
                      "sha256": "shaP"}}


def standin(name: str) -> List[str]:
    return (STAGE / f"argv_{name}_standin.txt").read_text().split()


@pytest.mark.parametrize("arm,seed,name", [("c0", 3501, "c0_s3501"), ("a1", 3501, "a1_s3501"),
                                           ("a2", 3501, "a2_s3501"), ("a3_mx", 3511, "a3_main_exploiter"),
                                           ("a6_lx", 3521, "a6_league_exploiter"), ("d1", 3501, "d1_s3501")])
def test_every_production_argv_equals_its_validated_stand_in(arm, seed, name):
    assert flags(K.build_argv(arm, seed, standin_call())) == flags(standin(name))


def toy_call(path: str = "models/rb_toy_ent_s4002/final_model.zip", step: int = 100081428) -> Dict:
    return {"side": "toy", "archive": [],
            "pstar": {"label": "toy_pstar", "path": path, "step": step, "sha256": "shaT"}}


def test_the_toy_argv_equals_its_validated_stand_in_but_for_c3s_warn():
    """The staged stand-in (9ebda190) typed K9(b) `fatal`; C3 (2026-10-19) moved the toy arms to `warn`. Nothing else moved."""
    want = flags(standin("toy_c0"))
    assert want["--behaviour-check"] == "fatal"
    want["--behaviour-check"] = "warn"
    assert flags(K.build_argv("toy_c0", 3601, toy_call())) == want


def test_a_and_c_share_everything_but_the_lever():
    call = standin_call()
    on, off = flags(K.build_argv("a1", 3502, call)), flags(K.build_argv("c0", 3502, call))
    lever = {"--stable-opponents", "--stable-opponent-selfplay-share"}
    assert set(on) - set(off) == lever
    assert {k: v for k, v in on.items() if k not in lever | {"--run-name"}} == \
        {k: v for k, v in off.items() if k != "--run-name"}


def test_unregistered_seeds_arms_and_sides_are_refused():
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("a1", 3511, standin_call())
    with pytest.raises(K.KitError, match="not one of"):
        K.build_argv("a7", 3501, standin_call())
    with pytest.raises(K.KitError, match="reads the toy call record"):
        K.build_argv("toy_a1", 3601, standin_call())
    with pytest.raises(K.KitError, match="needs the a3_mx phase-1 record"):
        K.build_argv("a3", 3501, standin_call())


def _exploiter_runs(tmp_path: Path, arm: str, step: int) -> Path:
    md = tmp_path / "models"
    for s in K.ARMS[arm].seeds:
        d = md / K.run_name(arm, s)
        d.mkdir(parents=True)
        (d / "final_model.zip").write_bytes(f"{arm}{s}".encode())
    return md


def test_the_phase_1_record_feeds_phase_2_and_refuses_a_short_final(tmp_path, monkeypatch):
    call = standin_call()
    md = _exploiter_runs(tmp_path, "a3_mx", 0)
    monkeypatch.setattr(K, "_final_step", lambda z: 185000055)
    rec = K.phase1_record("a3_mx", call, str(md), str(tmp_path / "p1.json"))
    assert [e["label"] for e in rec["exploiters"]] == ["mx_s3511", "mx_s3512", "mx_s3513"]
    f = flags(K.build_argv("a3", 3501, call, rec))
    assert f["--stable-opponent-selfplay-share"] == "0.4" and f["--stable-opponent-pfsp"] is True
    assert str(f["--stable-opponents"]).count(":mx_s35") == 3 and f["--run-name"] == "rb_x35_a3mx_s3501"
    with pytest.raises(K.KitError, match="phase-1 record is for a3_mx"):
        K.build_argv("a6", 3501, call, rec)
    with pytest.raises(K.KitError, match="written ONCE"):
        K.phase1_record("a3_mx", call, str(md), str(tmp_path / "p1.json"))
    monkeypatch.setattr(K, "_final_step", lambda z: 185000054)
    with pytest.raises(K.KitError, match="< the registered"):
        K.phase1_record("a3_mx", call, str(md), str(tmp_path / "p1b.json"))


def test_a_missing_exploiter_final_is_refused(tmp_path):
    md = _exploiter_runs(tmp_path, "a6_lx", 0)
    (md / "rb_x35_lx_s3523" / "final_model.zip").unlink()
    with pytest.raises(K.KitError, match="no final_model.zip"):
        K.phase1_record("a6_lx", standin_call(), str(md), str(tmp_path / "p1.json"))


def test_the_disk_check_counts_the_whole_remaining_batch():
    ok, msg = K.disk_check("/nonexistent", 20.68, thinning=False, existing=[], free_gib=318.0)
    assert not ok and "46 batch-1/2 fork(s)" in msg    # 26 batch-1 forks (AM-RP-c dropped A2 / toy A2) + 20 batch-2, the conditional ones counted
    ok, _ = K.disk_check("/nonexistent", 20.68, thinning=True, existing=[], free_gib=318.0)
    assert ok
    done = [K.run_name(a, s) for a, s in K.BATCH1[:7]]
    ok, msg = K.disk_check("/nonexistent", 20.68, thinning=False, existing=done, free_gib=900.0)   # 39 x 20.68 = 806.5
    assert ok and "39 batch-1/2" in msg
    ok, msg = K.disk_check("/nonexistent", 20.68, thinning=True, existing=[], free_gib=10.0)
    assert not ok and "not even this launch" in msg


def test_the_disk_check_counts_x47s_three_forks():
    """F-LS-1 / AM-4: X47's runs (look 1 and look 2) are batch-1 forks the disk check reserves room for
    (5 x 13.05 GiB = 65.25 GiB), and stops counting once they exist. Free space is well clear of the 65.25 boundary
    on both sides (standing rule 8)."""
    x47 = [K.run_name("toy_x47", s) for s in (3601, 3602, 3603, 3604, 3605)]
    assert x47 == [f"rb_x35t_x47d4_s{s}" for s in range(3601, 3606)]
    others = sorted({K.run_name(a, s) for a, s in K.BATCH1 + K.BATCH2} - set(x47))
    ok, msg = K.disk_check("/nonexistent", 13.05, thinning=False, existing=others, free_gib=75.0)
    assert ok and "5 batch-1/2 fork(s)" in msg, msg
    ok, msg = K.disk_check("/nonexistent", 13.05, thinning=False, existing=others, free_gib=55.0)
    assert not ok and "5 batch-1/2 fork(s)" in msg, msg
    ok, msg = K.disk_check("/nonexistent", 13.05, thinning=False, existing=others + x47, free_gib=1.0)
    assert ok and "0 batch-1/2 fork(s)" in msg, msg


def test_describe_names_the_dry_run_expectations():
    d = K.describe("a6_lx", 3522, standin_call())
    assert d["parent_run_dir"] == "models/rb_x26_s2601" and d["delta_text"] == "+5,000,000 steps"
    assert d["run_name"] == "rb_x35_lx_s3522" and json.dumps(d)


# ------------------------------------------------------------------------------- T54's post-spawn pool-seed check
def _seeded(tmp_path: Path, **over) -> Path:
    run = tmp_path / "rb_x35_a1arch_s3501"
    (run / "snapshots").mkdir(parents=True)
    rec = {"schema": 2, "fork_step": 180000055, "snapshots": ["snapshot_176000000.zip", "snapshot_180000055.zip"],
           "dropped_steps": [184000013, 188000021], **over}
    (run / "snapshots" / "pool_seed.json").write_text(json.dumps(rec))
    return run


LINE = ("🌱 [SELFPLAY] [pool] seeded 2 snapshots + metadata from rb_x26_s2601 (win_rate_vs_bots=81.00%) "
        "[files: summary.json] [step filter <= 180000055: DROPPED 2 later snapshot(s) at steps "
        "[184000013, 188000021], pruned ['pfsp_win_rates']]")


def test_the_pool_seed_check_passes_a_filtered_seed_matching_its_startup_line(tmp_path):
    run = _seeded(tmp_path)
    assert K.check_pool_seed("a1", str(run), standin_call(), LINE, 180000055) == ("PASS", [])
    st, _ = K.check_pool_seed("a1", str(run), standin_call(), "", 180000055)
    assert st == K.PENDING
    assert K.check_pool_seed("a1", str(tmp_path / "nothing"), standin_call(), LINE, 180000055)[0] == K.PENDING
    assert K.check_pool_seed("a3_mx", str(tmp_path / "nothing"), standin_call(), "", None) == ("PASS", [])


@pytest.mark.parametrize("over,line,why", [
    ({"fork_step": None}, LINE.replace("step filter <= 180000055: DROPPED 2 later snapshot(s) at steps "
                                       "[184000013, 188000021], pruned ['pfsp_win_rates']",
                                       "step filter OFF: the fork checkpoint's num_timesteps is UNREADABLE"),
     "fork_step is NULL"),
    ({"schema": 1}, LINE, "schema 1"),
    ({"fork_step": 180000054}, LINE, "!= P*'s num_timesteps"),
    ({"snapshots": ["snapshot_176000000.zip", "snapshot_184000013.zip"]}, LINE, "later than fork_step"),
    ({}, LINE.replace("DROPPED 2 later snapshot(s) at steps [184000013, 188000021]",
                      "DROPPED 1 later snapshot(s) at steps [184000013]"), "dropped steps"),
    ({}, LINE.replace("<= 180000055", "<= 170000000"), "step filter 170000000"),
])
def test_the_pool_seed_check_fails_every_t54_hazard(tmp_path, over, line, why):
    st, probs = K.check_pool_seed("c0", str(_seeded(tmp_path, **over)), standin_call(), line, 180000055)
    assert st == "FAIL" and any(why in p for p in probs), probs


def test_a_none_later_seed_passes(tmp_path):
    run = _seeded(tmp_path, dropped_steps=[])
    line = "🌱 [SELFPLAY] [pool] seeded 2 snapshots + metadata from x [files: ] [step filter <= 180000055: none later]"
    assert K.check_pool_seed("a2", str(run), standin_call(), line, 180000055) == ("PASS", [])


def test_d1_is_c0_plus_the_team_mix_and_nothing_else():
    """X38 / D1 (§4.2 of the diversity doc): b-ON = C0's argv + the ONE lever, both sides, the same P*, seed, steps."""
    call = standin_call()
    on, off = flags(K.build_argv("d1", 3502, call)), flags(K.build_argv("c0", 3502, call))
    assert set(on) - set(off) == {"--team-mix", "--team-mix-sides"}
    assert on["--team-mix"] == "w_forum_v1@ABC:0.5" and on["--team-mix-sides"] == "both"
    assert {k: v for k, v in on.items() if k not in {"--team-mix", "--team-mix-sides", "--run-name"}} == \
        {k: v for k, v in off.items() if k != "--run-name"}
    assert on["--run-name"] == "rb_x35_d1wide_s3502"
    assert [s for a, s in K.BATCH1 if a == "d1"] == [3501, 3502, 3503]


# ------------------------------------------------------- AMENDMENT D1-CORPUS (2026-10-20): the forum216b carve
def test_d1s_registered_corpus_is_the_committed_one():
    """D1_CORPUS is w_forum_v1@ABC as committed: rebuilt WITHOUT X54's sealed panel forum216b (1,982 teams), then
    without the level-5 team the label path cannot encode (AM-D1-FIX: 1,981)."""
    from main import heldout_panels as HP
    from utils.team_corpora import load_corpus

    c = load_corpus(K.D1_CORPUS["corpus"], K.D1_CORPUS["tier"])
    assert (len(c), c.tier_sha256, c.data_sha256) == (K.D1_CORPUS["n"], K.D1_CORPUS["tier_sha256"],
                                                      K.D1_CORPUS["data_sha256"]) == (1981, c.tier_sha256, c.data_sha256)
    assert "sfv2_5051" not in c.ids
    assert K.D1_LEVER[1] == f"{K.D1_CORPUS['corpus']}@{K.D1_CORPUS['tier']}:0.5" and K.ARM_CORPUS["d1"] == K.D1_CORPUS
    assert HP.hits(list(zip(c.ids, c.texts)), ["forum216b"]) == []


def _corpus_repo(tmp_path: Path, tiers_abc: Dict, data_sha: str, soak_sha: Union[str, None] = None,
                 verdict: str = "PASS", schema: str = K.D1_SOAK_SCHEMA, labels: Union[list, None] = None) -> str:
    import subprocess

    repo = tmp_path / "r"
    d = repo / "src/utils/team_corpora/w_forum_v1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"tiers": {"ABC": tiers_abc}, "data_sha256": data_sha}))
    if soak_sha is not None:
        (d / "soak_selfcheck.json").write_text(json.dumps({
            "schema": schema, "labels": ["belief", "spread"] if labels is None else labels, "verdict": verdict, "core_errors": [], "battles_planned": 39640, "battles_finished": 39640,
            "corpus": {"corpus": "w_forum_v1", "tier": "ABC", "data_sha256": soak_sha}}))
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, capture_output=True)
    return str(repo)


def test_corpus_check_reads_the_corpus_at_the_pin(tmp_path):
    want = K.D1_CORPUS
    tier = {"n": want["n"], "sha256": want["tier_sha256"]}
    good = _corpus_repo(tmp_path / "g", tier, want["data_sha256"], soak_sha=want["data_sha256"])
    ok, line = K.corpus_check("d1", "HEAD", good)
    assert ok and "1981 teams" in line and "39640 battles" in line
    # a pin from BEFORE the carve (the 2,424-team corpus) trains D1 on the confirmation panel: refused
    old_sha = "4af495c49a2df0266c8fe10c2691cea274e683da0f58c4e82d2a0124b7a17469"
    old = _corpus_repo(tmp_path / "o", {"n": 2424, "sha256": "7bcdc835" + "0" * 56}, old_sha, soak_sha=old_sha)
    ok, line = K.corpus_check("d1", "HEAD", old)
    assert not ok and "D1-CORPUS" in line and "n 2424 != 1981" in line
    # AM-D1-FIX: the pre-fix 1,982 corpus (it holds the level-5 sfv2_5051) is refused at a pin too
    pre = "7f42d95f7f08f667738fe6e8f2af33ede93f5dec78af6fa48ed3f72f3d231336"
    prefix = _corpus_repo(tmp_path / "p", {"n": 1982, "sha256": "73a76e808431" + "0" * 52}, pre, soak_sha=pre)
    ok, line = K.corpus_check("d1", "HEAD", prefix)
    assert not ok and "n 1982 != 1981" in line
    # AM-D1-FIX: a soak that did not drive the label path (schema v1, or no label family) is no soak of record
    for i, (schema, labels) in enumerate((("gen3_team_corpus_soak_v1", None), (K.D1_SOAK_SCHEMA, []))):
        blind = _corpus_repo(tmp_path / f"b{i}", tier, want["data_sha256"], soak_sha=want["data_sha256"], schema=schema,
                             labels=labels)
        ok, line = K.corpus_check("d1", "HEAD", blind)
        assert not ok and "LABEL-PATH crash soak" in line, (schema, labels, line)
    # the right corpus without a PASSing soak OF IT (none, the old corpus's, or a FAIL) is refused too
    for i, (soak, verdict) in enumerate(((None, "PASS"), (old_sha, "PASS"), (want["data_sha256"], "FAIL"))):
        unsoaked = _corpus_repo(tmp_path / f"u{i}", tier, want["data_sha256"], soak_sha=soak, verdict=verdict)
        ok, line = K.corpus_check("d1", "HEAD", unsoaked)
        assert not ok and "no PASSing LABEL-PATH crash soak" in line, (soak, verdict)
    ok, line = K.corpus_check("d1", "HEAD", str(tmp_path))          # not a repo / no corpus at the pin
    assert not ok
    assert K.corpus_check("c0", "HEAD", old) == (True, "c0 names no team corpus")
    assert K.main(["corpus-check", "--arm", "d1", "--pin", "HEAD", "--repo", old]) == 1
    assert K.main(["corpus-check", "--arm", "d1", "--pin", "HEAD", "--repo", good]) == 0


# ------------------------------------------------------------------------------ X47 (F-LS-1) and C3 (toy K9(b) warn)
def _validated_x47_call() -> Dict:
    """The toy call the 803a13e3 validation built X47 from, recovered from its argv file (the 200M STAND-IN for T*)."""
    t = (VALIDATED / "argv_x47_s3601.txt").read_text().split()
    return toy_call(t[t.index("--model") + 1], int(t[t.index("--steps") + 1]) - K.L_TOY)


def test_x47_is_the_validated_x47_argv_token_for_token_but_for_c3s_warn():
    """The kit builds the line `validate_batch1.sh` validated (checkargs 0, dry-run `grow : DECLARED trunk_layers 2 -> 4`
    at 803a13e3), in the same token ORDER (`--grow` between `--device cuda` and `--seed`); only K9(b) moved (C3)."""
    for seed in (3601, 3602, 3603):
        want = (VALIDATED / f"argv_x47_s{seed}.txt").read_text().split()
        i = want.index("--behaviour-check")
        assert want[i + 1] == "fatal"
        want[i + 1] = "warn"
        assert K.build_argv("toy_x47", seed, _validated_x47_call()) == want


def test_x47_is_an_alias_of_toy_x47_on_every_arm_taking_subcommand(tmp_path, monkeypatch, capsys):
    """The launch sheet says `x47` is accepted as `toy_x47`; `describe --arm x47` once died with "invalid choice". ONE
    alias table (`K.ARM_ALIASES`) must serve every subcommand with `--arm`, and `toy_x47` must keep working."""
    assert K.ARM_ALIASES == {"x47": "toy_x47"} and K.canonical_arm("x47") == "toy_x47"
    assert K.canonical_arm("toy_x47") == "toy_x47" and K.canonical_arm("c0") == "c0"
    call = tmp_path / "R.json"
    call.write_text(json.dumps(_validated_x47_call()))
    monkeypatch.setattr(K, "verify_call", lambda path: [])
    out = {}
    for arm in ("x47", "toy_x47"):
        assert K.main(["describe", "--arm", arm, "--seed", "3601", "--call", str(call)]) == 0
        out[arm] = json.loads(capsys.readouterr().out)
    assert out["x47"] == out["toy_x47"] and out["x47"]["arm"] == "toy_x47"
    assert out["x47"]["run_name"] == "rb_x35t_x47d4_s3601"
    # every other subcommand that takes --arm gets past argparse (a refusal for the missing files is NOT a parse error)
    for argv in (["stage-check", "--seed", "3601", "--stage", str(tmp_path)],
                 ["pool-check", "--call", str(call), "--stage", str(tmp_path)],
                 ["pool-seed-check", "--run-dir", str(tmp_path), "--call", str(call)],
                 ["validate-run", "--seed", "3601", "--call", str(call), "--dryrun", str(tmp_path / "d"),
                  "--checkargs", str(tmp_path / "c"), "--rc-dryrun", "0", "--rc-checkargs", "0"]):
        try:
            K.main([argv[0], "--arm", "x47", *argv[1:]])
        except SystemExit as exc:  # argparse: an invalid choice would land here
            raise AssertionError(f"{argv[0]} --arm x47 died in argparse: {capsys.readouterr().err}") from exc
        assert "invalid choice" not in capsys.readouterr().err
    with pytest.raises(SystemExit):   # an unknown arm is still refused (x48 is a real arm since 2026-10-27)
        K.main(["describe", "--arm", "x49", "--seed", "3601", "--call", str(call)])


def test_x47_is_toy_c0_plus_the_grow_lever_and_nothing_else():
    call = toy_call()
    on, off = flags(K.build_argv("toy_x47", 3602, call)), flags(K.build_argv("toy_c0", 3602, call))
    assert set(on) - set(off) == {"--grow"} and set(off) <= set(on)
    assert on["--grow"] == "trunk_layers=4"
    assert {k: v for k, v in on.items() if k not in {"--grow", "--run-name"}} == \
        {k: v for k, v in off.items() if k != "--run-name"}
    assert on["--run-name"] == "rb_x35t_x47d4_s3602" and on["--steps"] == str(100081428 + 70_000_000)
    d = K.describe("toy_x47", 3602, call)
    assert d["side"] == "toy" and d["delta_text"] == "+70,000,000 steps" and d["parent_run_dir"] == "models/rb_toy_ent_s4002"
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("toy_x47", 3606, call)               # X47 is registered at seeds 3601-3605 (AM-4) only
    for s in (3604, 3605):                                # AM-4: X47's look 2, paired with toy C0 at the same seed
        on, off = flags(K.build_argv("toy_x47", s, call)), flags(K.build_argv("toy_c0", s, call))
        assert set(on) - set(off) == {"--grow"} and on["--seed"] == off["--seed"] == str(s)
    with pytest.raises(K.KitError, match="reads the toy call record"):
        K.build_argv("toy_x47", 3601, standin_call())


def test_c3_the_toy_arms_run_k9b_warn_under_x34s_ceilings_and_production_is_unchanged():
    toys = [n for n, a in K.ARMS.items() if a.side == "toy"]
    assert sorted(toys) == ["toy_a1", "toy_a2", "toy_c0", "toy_c0n4", "toy_lrfloor", "toy_n4ffn", "toy_r0", "toy_sprt",
                            "toy_x47"]
    for n in toys:
        s = K.ARMS[n].seeds[0]                     # 3601, or toy R0's 3631 (AM-R0)
        assert flags(K.build_argv(n, s, toy_call()))["--behaviour-check"] == "warn", n
        d = K.describe(n, s, toy_call())
        assert d["behaviour"] == "warn"
        assert d["k9b_ceilings"] == {"judged_max": 1e-3, "p99": 1e-4, "non_finite": "STOP", "rule8_rel": 1e-9}
    for n, a in K.ARMS.items():   # production keeps what the kit said before C3: `warn` (X26's regime), no toy ceilings
        if a.side == "production":
            tgt = ({"path": f"models/{K.run_name(n, a.seeds[0])}/final_model.zip", "step": 300000170}
                   if a.phase == 3 else None)   # a G-E reader (main.x35.ge) reads its target's final
            if a.phase == 5:                    # an X71 responder (main.x35.x71) forks its target's final
                tgt = {"run": K._X71.target_run(n), "path": "models/t/final_model.zip", "step": 300000170}
            if a.phase == 6:                    # an A3′ decider responder (main.x35.a3p) forks its target's final
                tgt = {"run": K._A3P.target_run(n), "path": "models/t/final_model.zip", "step": 300000170}
            if n == "a3p":                      # forks only the REGISTERED P*, never a stand-in's (a3p_test)
                assert a.behaviour == "warn"
                continue
            d = K.describe(n, a.seeds[0], standin_call(), _p1(n), tgt)
            assert a.behaviour == "warn" and d["k9b_ceilings"] is None, n


def _p1(arm: str):
    """A phase-1 record for a phase-2 arm (the standin_call's P*), else None."""
    a = K.ARMS[arm]
    if a.phase != 2:
        return None
    return {"arm": a.phase1_of, "pstar_sha256": "shaP",
            "exploiters": [{"path": f"/x/{i}.zip", "label": f"e{i}"} for i in range(3)]}


def test_batch1_keeps_c2s_x47_interleave_and_the_toy_calibration_last():
    """C2 (orchestrator, 2026-10-19) inside AM-9's order (the whole list: ``batch_test.test_batch1_is_am9s_order_...``):
    X47 beside its toy C0 in counterbalanced pairs, at look 1 (ABA) and look 2 (BA, AB), the toy block (T1, T1b) FIRST,
    production after it, and the toy calibration (toy A1, AM-3's conditional stage; toy A2 DROPPED by AM-RP-c) last."""
    pos = {(a, s): i for i, (a, s) in enumerate(K.BATCH1)}
    first = []
    for s in (3601, 3602, 3603, 3604, 3605):
        assert abs(pos["toy_c0", s] - pos["toy_x47", s]) == 1, s    # X47 runs right beside its own C0
        first.append("toy_c0" if pos["toy_c0", s] < pos["toy_x47", s] else "toy_x47")
    assert first == ["toy_c0", "toy_x47", "toy_c0", "toy_x47", "toy_c0"]   # box drift lands on neither side
    assert {a for a, _ in K.BATCH1[-3:]} == {"toy_a1"}                     # AM-RP-c: toy A2 DROPPED
    block = [(a, s) for a, s in K.BATCH1 if a in ("toy_c0", "toy_x47")]
    assert list(K.BATCH1[:len(block)]) == block                                  # AM-9: the toy block opens the batch
    assert max(pos[f] for f in block) < min(pos[a, s] for a, s in K.BATCH1 if not a.startswith("toy_"))   # production after


def test_a_grown_pool_seed_record_passes_the_check(tmp_path):
    """X47's seeded pool is GROWN at the child's start, which adds a `grown` block to pool_seed.json; T54's check
    (run on the toy_x47 arm after the spawn) must read that record as it reads any other."""
    run = _seeded(tmp_path, grown={"fields": {"trunk_layers": {"parent": 2, "child": 4}}, "snapshots": ["a.zip"],
                                   "skipped": []})
    assert K.check_pool_seed("toy_x47", str(run), standin_call(), LINE, 180000055) == ("PASS", [])


# ----------------------------------------------------- validate_batch1.sh's verdict on one argv's transcripts
def _transcripts(arm_file: str):
    return ((VALIDATED / f"dryrun_{arm_file}.txt").read_text(), (VALIDATED / f"checkargs_{arm_file}.txt").read_text())


def _fatal_era(d: Dict) -> Dict:
    """The 803a13e3 transcripts were taken BEFORE C3, so they read `K9(b) check : fatal`; the verdict compares the arm's
    mode with what the transcript printed, so these cases hand it the mode those transcripts were made under."""
    return dict(d, behaviour="fatal")


def test_the_verdict_passes_a_real_x47_transcript_and_shows_its_declared_growth():
    dry, chk = _transcripts("x47_s3601")
    ok, line = K.check_validation(_fatal_era(K.describe("toy_x47", 3601, _validated_x47_call())), dry, chk, 0, 0)
    assert ok, line
    assert "verdict=PASS" in line and "grow=[DECLARED trunk_layers 2 -> 4]" in line and "delta=[+70,000,000 steps]" in line
    assert "gib=[13.05]" in line and "would_launch=1" in line


def test_the_verdict_passes_a_real_toy_c0_transcript_with_no_growth_line():
    dry, chk = _transcripts("toy_c0_s3601")
    ok, line = K.check_validation(_fatal_era(K.describe("toy_c0", 3601, _validated_x47_call())), dry, chk, 0, 0)
    assert ok and "grow=[none]" in line, line      # the always-printed "(child-only: a declared growth's ...)" is no growth line


@pytest.mark.parametrize("what,arm,dry_edit,chk_edit,rcs,why", [
    ("x47 lost its growth line in the dry-run", "toy_x47", ("grow        : DECLARED", "grow        : (no)"), None, (0, 0),
     "dry-run declared growth None"),
    ("x47 lost its growth line in checkargs", "toy_x47", None, ("declared growth (--grow)", "declared growth (--no)"),
     (0, 0), "checkargs declared growth None"),
    ("a checkargs refusal", "toy_x47", None, None, (2, 0), "checkargs exit 2"),
    ("a dry-run refusal", "toy_x47", None, None, (0, 2), "dry-run exit 2"),
    ("no 'would launch'", "toy_x47", ("this command would launch", "this command would NOT launch"), None, (0, 0),
     "would launch"),
    ("the wrong step arithmetic", "toy_x47", ("+70,000,000 steps", "+20,000,000 steps"), None, (0, 0), "step arithmetic"),
    ("the wrong parent", "toy_x47", ("FORK of /", "FORK of /nowhere/"), None, (0, 0), "role is not FORK of"),
    ("a K9(b) mode that is not the arm's", "toy_x47", ("K9(b) check : fatal", "K9(b) check : off"), None, (0, 0),
     "dry-run K9(b) mode 'off'"),
    ("the trainer's arch check missing", "toy_x47", ("✓ fork arch", "? fork arch"), None, (0, 0), "fork arch"),
])
def test_the_verdict_fails_each_hazard(what, arm, dry_edit, chk_edit, rcs, why):
    dry, chk = _transcripts("x47_s3601")
    if dry_edit:
        assert dry_edit[0] in dry, what
        dry = dry.replace(*dry_edit)
    if chk_edit:
        assert chk_edit[0] in chk, what
        chk = chk.replace(*chk_edit)
    ok, line = K.check_validation(_fatal_era(K.describe(arm, 3601, _validated_x47_call())), dry, chk, *rcs)
    assert not ok and "verdict=FAIL" in line and why in line, (what, line)


def test_the_verdict_fails_a_growth_line_on_an_arm_that_declared_none_and_a_c3_mode_mismatch():
    dry, chk = _transcripts("x47_s3601")           # X47's transcripts read against the toy C0 arm: an unexpected growth
    ok, line = K.check_validation(_fatal_era(K.describe("toy_c0", 3601, _validated_x47_call())), dry, chk, 0, 0)
    assert not ok and "declared growth 'trunk_layers 2 -> 4' != None" in line
    ok, line = K.check_validation(K.describe("toy_x47", 3601, _validated_x47_call()), dry, chk, 0, 0)   # C3: warn
    assert not ok and "K9(b) mode 'fatal' != the arm's 'warn'" in line      # a pre-C3 (fatal) transcript no longer passes


# ------------------------------------------------------------------------- AM-D3 (2026-10-25): X41 / D3, set mutation
def test_d3_is_c0_plus_the_set_mutation_mix_and_nothing_else():
    """X41 / D3 (§4.5 (a) of the diversity doc; PREREG x41_d3_setmut_2026-10-25): b-ON = C0's argv token for token +
    the ONE lever (``--team-mix d3_setmut_v1@ALL:0.3``, both sides), the same P*, seed, steps; look 2 at s3504-s3505."""
    call = standin_call()
    for seed in K.PROD_SEEDS:
        on, off = K.build_argv("d3", seed, call), K.build_argv("c0", seed, call)
        assert on[:-2] == off[:-2][:off.index("--seed")] + list(K.D3_LEVER) + ["--seed", str(seed)]
        assert on[-2:] == ["--run-name", f"rb_x35_d3mut_s{seed}"] and off[-1] == f"rb_x35_c0_s{seed}"
    assert K.D3_LEVER == ("--team-mix", "d3_setmut_v1@ALL:0.3", "--team-mix-sides", "both")
    assert K.ARM_CORPUS["d3"] is K.D3_CORPUS and K.D3_LEVER[1] == f"{K.D3_CORPUS['corpus']}@{K.D3_CORPUS['tier']}:0.3"
    d = K.describe("d3", 3501, call)
    assert d["delta_text"] == "+20,000,000 steps" and d["parent_run_dir"].endswith("rb_x26_s2601")


def test_d3s_registered_corpus_is_the_committed_one_and_parses_as_its_lever():
    from agents.training.matchup_spec import parse_team_mix
    from utils.team_corpora import load_corpus

    c = load_corpus(K.D3_CORPUS["corpus"], K.D3_CORPUS["tier"])
    assert (len(c), c.tier_sha256, c.data_sha256) == (K.D3_CORPUS["n"], K.D3_CORPUS["tier_sha256"],
                                                      K.D3_CORPUS["data_sha256"])
    assert parse_team_mix(K.D3_LEVER[1]) == ("d3_setmut_v1", "ALL", 0.3)


def test_corpus_check_reads_d3s_corpus_at_the_pin(tmp_path):
    import subprocess

    want = K.D3_CORPUS
    repo = tmp_path / "r"
    d = repo / "src/utils/team_corpora/d3_setmut_v1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"tiers": {"ALL": {"n": want["n"], "sha256": want["tier_sha256"]}},
                                                 "data_sha256": want["data_sha256"]}))
    (d / "soak_selfcheck.json").write_text(json.dumps({
        "schema": K.D1_SOAK_SCHEMA, "labels": ["belief", "spread"], "verdict": "PASS", "core_errors": [],
        "battles_planned": 57520, "battles_finished": 57520,
        "corpus": {"corpus": "d3_setmut_v1", "tier": "ALL", "data_sha256": want["data_sha256"]}}))
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, capture_output=True)
    ok, line = K.corpus_check("d3", "HEAD", str(repo))
    assert ok and "2876 teams" in line and "57520 battles" in line, line
    ok, line = K.corpus_check("d1", "HEAD", str(repo))            # D1's corpus is not at this pin
    assert not ok


# ---------------------------------------------------------------- AM-N1P (2026-10-26): X61P / N1-P, procedural breadth
def test_n1p_is_c0_plus_the_procedural_mix_and_nothing_else():
    """X61P / N1-P (the X61 review's recommended design; PREREG x61p_n1_production_2026-10-26): b-ON = C0's argv token
    for token + the ONE lever (``--team-mix n1_proc_v1@ALL:0.5``, both sides), the same P*, seed, steps."""
    call = standin_call()
    for seed in K.PROD_SEEDS:
        on, off = K.build_argv("n1p", seed, call), K.build_argv("c0", seed, call)
        assert on[:-2] == off[:-2][:off.index("--seed")] + list(K.N1P_LEVER) + ["--seed", str(seed)]
        assert on[-2:] == ["--run-name", f"rb_x35_n1p_s{seed}"] and off[-1] == f"rb_x35_c0_s{seed}"
    assert K.N1P_LEVER == ("--team-mix", "n1_proc_v1@ALL:0.5", "--team-mix-sides", "both")
    assert K.ARM_CORPUS["n1p"] is K.N1P_CORPUS
    assert K.N1P_LEVER[1] == f"{K.N1P_CORPUS['corpus']}@{K.N1P_CORPUS['tier']}:0.5"
    d = K.describe("n1p", 3501, call)
    assert d["delta_text"] == "+20,000,000 steps" and d["parent_run_dir"].endswith("rb_x26_s2601")


def test_n1ps_registered_corpus_is_the_committed_one_and_parses_as_its_lever():
    from agents.training.matchup_spec import parse_team_mix
    from utils.team_corpora import load_corpus

    c = load_corpus(K.N1P_CORPUS["corpus"], K.N1P_CORPUS["tier"])
    assert (len(c), c.tier_sha256, c.data_sha256) == (K.N1P_CORPUS["n"], K.N1P_CORPUS["tier_sha256"],
                                                      K.N1P_CORPUS["data_sha256"])
    assert parse_team_mix(K.N1P_LEVER[1]) == ("n1_proc_v1", "ALL", 0.5)


def test_corpus_check_passes_n1p_at_its_registered_pin_and_fails_at_the_side_pin():
    from main.x35 import batch as B
    from utils.paths import repo_root

    ok, line = K.corpus_check("n1p", B.N1P_PIN, str(repo_root()))
    assert ok and "12000 teams" in line and "120000 battles" in line, line
    ok, line = K.corpus_check("n1p", B.N1P_PIN_BASE, str(repo_root()))
    assert not ok and "holds no" in line, line


# ------------------------------------------------- X48 (PREREG x48_kffn_production_2026-10-27): per-token-kind FFN experts
X48_DIR = repo_path("designs/research_state/measurements/x48_kffn_production_2026-10-27")


def _real_production_call() -> Dict:
    """The frozen production R's call record (P* = rb_x26_s2601 @280,000,170), as committed."""
    return json.loads((STAGE / "reference_population_production.json").read_text())


def test_x48_is_the_validated_argv_token_for_token():
    """The kit builds exactly the line checkargs / the dry run validated at f4b25238 (PREREG §2)."""
    want = (X48_DIR / "argv_x48_s3501.txt").read_text().split()
    assert K.build_argv("x48", 3501, _real_production_call()) == want


def test_x48_is_c0_plus_the_grow_lever_and_nothing_else():
    call = standin_call()
    for seed in (3501, 3502, 3503):
        on, off = K.build_argv("x48", seed, call), K.build_argv("c0", seed, call)
        assert on[:-2] == off[:-2][:off.index("--seed")] + list(K.X48_LEVER) + ["--seed", str(seed)]
        assert on[-2:] == ["--run-name", f"rb_x35_x48kffn_s{seed}"]
    assert K.X48_LEVER == ("--grow", "trunk_ffn_by_kind=on")
    d = K.describe("x48", 3502, call)
    assert d["side"] == "production" and d["delta_text"] == "+20,000,000 steps" and d["behaviour"] == "warn"
    assert d["parent_run_dir"].endswith("rb_x26_s2601") and d["k9b_ceilings"] is None


@pytest.mark.parametrize("seed", [3504, 3505, 3500, 3601])
def test_x48_refuses_every_seed_but_the_one_registered_look(seed):
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("x48", seed, standin_call())


def test_x48_refuses_the_toy_call_and_no_alias_or_variant_reaches_it(capsys):
    with pytest.raises(K.KitError, match="reads the production call record"):
        K.build_argv("x48", 3501, toy_call())
    for name in ("X48", "x48kffn", "toy_x48", "x48b"):
        assert K.canonical_arm(name) == name
        with pytest.raises(K.KitError, match="is not one of"):
            K.build_argv(name, 3501, standin_call())
        with pytest.raises(SystemExit):
            K.main(["describe", "--arm", name, "--seed", "3501", "--call", "/nonexistent"])
        capsys.readouterr()


def test_the_growth_each_arm_must_declare():
    assert K.ARM_GROWTH == {"toy_x47": "trunk_layers 2 -> 4", "x48": "trunk_ffn_by_kind 'off' -> 'on'",
                            "toy_n4ffn": "trunk_ffn_dim 256 -> 1024"}
    for arm in K.ARMS:
        argv = K.build_argv(arm, K.ARMS[arm].seeds[0], toy_call() if K.ARMS[arm].side == "toy" else standin_call()) \
            if K.ARMS[arm].phase == 0 and arm not in ("x52", "a3p") else None   # a3p: the registered P* only
        if argv is not None:
            assert ("--grow" in argv) == (arm in K.ARM_GROWTH), arm


def _x48_transcripts():
    return ((X48_DIR / "dryrun_x48_s3501.txt").read_text(), (X48_DIR / "checkargs_x48_s3501.txt").read_text())


def _visible(dry: str) -> str:
    """The registration's dry run hid the card (rule 5); the chain re-runs it visible. Model that one line only."""
    return dry.replace("this command would NOT launch", "this command would launch")


def test_the_verdict_passes_the_real_x48_transcripts_and_shows_its_declared_growth():
    dry, chk = _x48_transcripts()
    ok, line = K.check_validation(K.describe("x48", 3501, _real_production_call()), _visible(dry), chk, 0, 0)
    assert ok, line
    assert "grow=[DECLARED trunk_ffn_by_kind 'off' -> 'on']" in line


def test_the_verdict_fails_x48_transcripts_read_as_c0_or_as_x47s_growth():
    dry, chk = _x48_transcripts()
    call = _real_production_call()
    ok, line = K.check_validation(K.describe("c0", 3501, call), _visible(dry), chk, 0, 0)
    assert not ok and "declared growth" in line, line                 # a growth line on an arm that declares none
    ok, line = K.check_validation(K.describe("x48", 3501, call),
                                  _visible(dry).replace("trunk_ffn_by_kind 'off' -> 'on'", "trunk_layers 3 -> 4"),
                                  chk.replace("trunk_ffn_by_kind 'off' -> 'on'", "trunk_layers 3 -> 4"), 0, 0)
    assert not ok and "trunk_ffn_by_kind" in line, line
    ok, line = K.check_validation(K.describe("x48", 3501, call), dry, chk, 0, 3)   # the hidden card: exit 3
    assert not ok and "dry-run exit 3" in line, line


# ------------------------------------------------- X67 (PREREG x67_entropy_screen_2026-11-09): the entropy-coefficient screen
X67_DIR = repo_path("designs/research_state/measurements/x67_entropy_screen_2026-11-09")
X67_SEEDS = (6701, 6702, 6703)


def _x67_transcripts(seed: int = 6701):
    return ((X67_DIR / f"dryrun_x67_s{seed}.txt").read_text(), (X67_DIR / f"checkargs_x67_s{seed}.txt").read_text())


@pytest.mark.parametrize("seed", X67_SEEDS)
def test_x67_is_the_validated_argv_token_for_token(seed):
    """The kit builds exactly the lines checkargs / the dry run validated at f4b25238 (PREREG §7)."""
    want = (X67_DIR / f"argv_x67_s{seed}.txt").read_text().split()
    assert K.build_argv("x67", seed, _real_production_call()) == want


def test_x67_is_c0_plus_the_entropy_lever_and_nothing_else():
    """The control is the banked C0 fork: the same argv less the lever, so the cross reads ONE difference."""
    call = standin_call()
    for seed in X67_SEEDS:
        on, off = K.build_argv("x67", seed, call), K.build_argv("c0", 3501, call)
        cut = off.index("--seed")
        assert on[:-2] == off[:cut] + list(K.X67_LEVER) + ["--seed", str(seed)]
        assert off[cut:cut + 2] == ["--seed", "3501"] and on[-2:] == ["--run-name", f"rb_x35_x67ent_s{seed}"]
    assert K.X67_LEVER == ("--ent-coef", "0.0125") and K.X67_SEEDS == X67_SEEDS
    assert K.ARM_TYPED_RECIPE["x67"] == (("ent_coef", "0.0125", "--ent-coef"),) and "x67" not in K.ARM_GROWTH
    d = K.describe("x67", 6702, call)
    assert d["side"] == "production" and d["delta_text"] == "+20,000,000 steps" and d["behaviour"] == "warn"
    assert d["parent_run_dir"].endswith("rb_x26_s2601") and d["k9b_ceilings"] is None


def test_x67_seeds_are_disjoint_from_every_other_arm():
    """A seed names a run and a pool RNG stream; X67's must be no sibling's (the PREREG's seed search, as a test)."""
    others = {s for name, arm in K.ARMS.items() if name != "x67" for s in arm.seeds}
    assert not others & set(X67_SEEDS), others & set(X67_SEEDS)


@pytest.mark.parametrize("seed", [3501, 3506, 6700, 6704])
def test_x67_refuses_every_seed_but_its_three(seed):
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("x67", seed, standin_call())


def test_x67_refuses_the_toy_call_and_no_alias_or_variant_reaches_it(capsys):
    with pytest.raises(K.KitError, match="reads the production call record"):
        K.build_argv("x67", 6701, toy_call())
    for name in ("X67", "x67ent", "toy_x67", "x67b"):
        assert K.canonical_arm(name) == name
        with pytest.raises(K.KitError, match="is not one of"):
            K.build_argv(name, 6701, standin_call())
        with pytest.raises(SystemExit):
            K.main(["describe", "--arm", name, "--seed", "6701", "--call", "/nonexistent"])
        capsys.readouterr()


@pytest.mark.parametrize("seed", X67_SEEDS)
def test_the_verdict_passes_the_real_x67_transcripts_and_shows_the_typed_lever(seed):
    dry, chk = _x67_transcripts(seed)
    ok, line = K.check_validation(K.describe("x67", seed, _real_production_call()), _visible(dry), chk, 0, 0)
    assert ok, line
    assert "typed=[ent_coef 0.0125]" in line and "grow=[none]" in line and "human_data=[off]" in line


def test_the_verdict_fails_x67_transcripts_whose_lever_did_not_reach_the_config():
    """`It launches` is not `it is the experiment`: a transcript that resolves C0's 0.05, or another typed value, or
    a lever that only one tool shows, FAILS; so does the hidden card's exit 3 and a C0 argv that types the flag."""
    dry, chk = _x67_transcripts()
    call = _real_production_call()
    d = K.describe("x67", 6701, call)
    typed = "ent_coef                 0.0125     (TYPED)"
    assert typed in dry and typed in chk
    for bad in ("ent_coef                 0.05       (restored from the record)", typed.replace("0.0125", "0.025")):
        ok, line = K.check_validation(d, _visible(dry).replace(typed, bad), chk.replace(typed, bad), 0, 0)
        assert not ok and "dry-run typed ent_coef" in line and "checkargs typed ent_coef" in line, line
    ok, line = K.check_validation(d, _visible(dry), chk.replace(typed, "ent_coef                 0.05       (x)"), 0, 0)
    assert not ok and "checkargs typed ent_coef [] != the arm's lever ['0.0125']" in line, line
    ok, line = K.check_validation(d, dry, chk, 0, 3)
    assert not ok and "dry-run exit 3" in line, line
    c0 = dict(K.describe("c0", 3501, call))
    ok, line = K.check_validation(c0, _visible(dry), chk, 0, 0)       # X67's transcripts are not C0's
    assert not ok and "checkargs shows a TYPED ent_coef, but c0 declares none" in line and "typed=" not in line, line
    c0_chk = chk.replace(typed, "ent_coef                 0.05       (restored from the record)")
    ok, line = K.check_validation(c0, _visible(dry), c0_chk, 0, 0)
    assert ok, line
    c0["argv"] = list(c0["argv"]) + ["--ent-coef", "0.0125"]
    ok, line = K.check_validation(c0, _visible(dry), c0_chk, 0, 0)
    assert not ok and "types --ent-coef but the arm declares no typed ent_coef" in line, line


# ------------------------------------------------- X63-C (X63 review B1 fix 3): the control replicate from X26 @380M
#: X26c's RECORDED argv, the launcher's own flags (``--restart-interval-hours 24 --pin-commit f4b25238…``, which
#: ``launch_x35.sh`` adds) removed: ``models/rb_x26c_s2601/metadata.json`` ``original_command`` (immutable; read
#: 2026-10-28 through json). Embedded, never read from models/, so this test needs no run archive.
#: The ``--model`` path is the call record's own models dir (the frozen record names this machine's absolute path),
#: never a literal home path here.
X26C_ARGV = ("--model " + str(Path(_real_production_call()["pstar"]["path"]).parents[2])
             + "/rb_x26_s2601/checkpoints/checkpoint_380000195_steps.zip "
             "--behaviour-check warn --steps 480000195 --checkpoint-every-steps 1000000 --device cuda --seed 2601 "
             "--run-name rb_x26c_s2601").split()


def test_x63c_is_x26cs_recorded_argv_with_only_the_seed_and_run_changed():
    want = list(X26C_ARGV)
    want[want.index("--seed") + 1] = "6302"
    want[want.index("--run-name") + 1] = "rb_x63c_s6302"
    got = K.build_argv("x63c", 6302, _real_production_call())
    assert got == want                                                   # token for token, the order too
    assert [i for i, (g, x) in enumerate(zip(got, X26C_ARGV)) if g != x] == [want.index("6302"), len(want) - 1]


def test_x63c_forks_x26_at_380m_not_pstar():
    call = _real_production_call()
    s = K.start_node("x63c", call)
    assert s["step"] == 380_000_195 and s["sha256"].startswith("7e0ebe942eaa")
    assert s["path"].endswith("/rb_x26_s2601/checkpoints/checkpoint_380000195_steps.zip")
    assert K.start_node("c0", call)["path"] == call["pstar"]["path"]                     # every other arm: P*
    d = K.describe("x63c", 6302, standin_call())          # the stand-in's start file is absent: no sha to compare
    assert d["delta_text"] == "+100,000,000 steps" and d["delta_steps"] == 100_000_000 and d["behaviour"] == "warn"
    assert d["parent_run_dir"] == "models/rb_x26_s2601" == K.describe("c0", 3501, standin_call())["parent_run_dir"]
    assert d["run_name"] == "rb_x63c_s6302" and d["side"] == "production" and d["k9b_ceilings"] is None
    assert set(flags(d["argv"])) == set(flags(K.build_argv("c0", 3501, standin_call())))   # no lever: C0's flags


@pytest.mark.parametrize("seed", [6301, 6303, 3501, 2601])
def test_x63c_refuses_every_seed_but_6302(seed):
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("x63c", seed, standin_call())


def test_x63c_refuses_the_toy_call_and_a_pstar_outside_x26():
    with pytest.raises(K.KitError, match="reads the production call record"):
        K.build_argv("x63c", 6302, toy_call())
    other = standin_call()
    other["pstar"] = dict(other["pstar"], path="models/rb_x99_s1/checkpoints/checkpoint_180000055_steps.zip")
    with pytest.raises(K.KitError, match="not rb_x26_s2601"):
        K.build_argv("x63c", 6302, other)


def _x63c_tree(tmp_path: Path, start_bytes: bytes = b"x26 at 380M"):
    """A fake models/: rb_x26_s2601 (P*'s run, the 380M checkpoint, 3 snapshots) + rb_x26c_s2601's pool_seed.json."""
    models = tmp_path / "models"
    ck = models / "rb_x26_s2601" / "checkpoints"
    ck.mkdir(parents=True)
    (ck / "checkpoint_380000195_steps.zip").write_bytes(start_bytes)
    snaps = models / "rb_x26_s2601" / "snapshots"
    snaps.mkdir()
    for st in (164000130, 376000163, 279000000):
        (snaps / f"snapshot_{st:012d}.zip").write_bytes(f"s{st}".encode())
    ref = models / "rb_x26c_s2601" / "snapshots"
    ref.mkdir(parents=True)
    names = sorted(f"snapshot_{st:012d}.zip" for st in (164000130, 279000000, 376000163))
    (ref / "pool_seed.json").write_text(json.dumps({"schema": 2, "parent_run_name": "rb_x26_s2601",
                                                    "fork_step": 380000195, "snapshots": names}))
    call = {"side": "production", "archive": [],
            "pstar": {"label": "x26_pstar", "path": str(ck / "checkpoint_280000170_steps.zip"), "step": 280000170,
                      "sha256": "shaP"}}
    return models, call, names


def test_x63c_describe_refuses_a_start_file_whose_sha256_moved(tmp_path, monkeypatch):
    models, call, _ = _x63c_tree(tmp_path)
    with pytest.raises(K.KitError, match="the file moved"):
        K.describe("x63c", 6302, call)
    from main.x35.refpop import sha256_file
    monkeypatch.setitem(K.X63C_START, "sha256", sha256_file(models / "rb_x26_s2601" / "checkpoints"
                                                            / "checkpoint_380000195_steps.zip"))
    assert K.describe("x63c", 6302, call)["parent_run_dir"] == str(models / "rb_x26_s2601")
    K.describe("c0", 3501, call)                                       # P*-forking arms never hash a start file


X63C_LINE = "🌱 [SELFPLAY] [pool] seeded 3 snapshots + metadata from rb_x26_s2601 [step filter <= 380000195: none later]"


def _x63c_seeded(tmp_path: Path, names, fork_step: int = 380000195) -> Path:
    run = tmp_path / "rb_x63c_s6302"
    (run / "snapshots").mkdir(parents=True)
    (run / "snapshots" / "pool_seed.json").write_text(json.dumps(
        {"schema": 2, "fork_step": fork_step, "snapshots": list(names), "dropped_steps": []}))
    return run


def test_x63c_pool_seed_passes_at_380m_with_x26cs_set_and_fails_with_pstars(tmp_path):
    _, call, names = _x63c_tree(tmp_path)
    ref = K.reference_pool_names("x63c", call)
    assert ref == names
    run = _x63c_seeded(tmp_path / "a", names)
    assert K.check_pool_seed("x63c", str(run), call, X63C_LINE, 380000195, ref) == ("PASS", [])
    # P*'s step: the record, the startup line and the checkpoint all at 280,000,170
    run = _x63c_seeded(tmp_path / "b", names[:2], fork_step=280000170)
    st, probs = K.check_pool_seed("x63c", str(run), call, X63C_LINE.replace("380000195", "280000170"), 280000170, ref)
    assert st == "FAIL" and any("registered step 380000195" in p for p in probs), probs
    # P*'s seeded set (what the side's record holds) at the right step
    run = _x63c_seeded(tmp_path / "c", names[:2])
    st, probs = K.check_pool_seed("x63c", str(run), call, X63C_LINE, 380000195, ref)
    assert st == "FAIL" and any("missing ['snapshot_000376000163.zip']" in p for p in probs), probs


@pytest.mark.parametrize("over,why", [({"fork_step": 280000170}, "fork_step 280000170"), ({"schema": 1}, "schema 1"),
                                      ({"parent_run_name": "rb_x35_c0_s3501"}, "not the start node's run"),
                                      ({"snapshots": []}, "no seeded snapshot")])
def test_x63c_refuses_a_reference_that_is_not_a_seed_of_its_start_node(tmp_path, over, why):
    models, call, _ = _x63c_tree(tmp_path)
    p = models / "rb_x26c_s2601" / "snapshots" / "pool_seed.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), **over)))
    with pytest.raises(K.KitError, match=why):
        K.reference_pool_names("x63c", call)


def test_x63c_pool_check_compares_with_x26c_and_never_writes_the_sides_record(tmp_path, capsys):
    models, call, _ = _x63c_tree(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    cf = tmp_path / "call.json"
    cf.write_text(json.dumps(call))
    for extra in ([], ["--write"]):
        assert K.main(["pool-check", "--arm", "x63c", "--call", str(cf), "--stage", str(stage), *extra]) == 0
        out = capsys.readouterr().out
        assert "PASS" in out and "rb_x26c_s2601's recorded seed (3 snapshot(s)" in out, out
    assert "--write records nothing for x63c" in out and not list(stage.iterdir())      # no POOL_FILE, nothing at all
    (models / "rb_x26_s2601" / "snapshots" / "snapshot_000300000000.zip").write_bytes(b"new")
    assert K.main(["pool-check", "--arm", "x63c", "--call", str(cf), "--stage", str(stage), "--write"]) == 1
    assert "extra ['snapshot_000300000000.zip']" in capsys.readouterr().out and not list(stage.iterdir())


def test_x63c_pool_seed_check_cli_reads_x26cs_set_and_its_start_steps(tmp_path, capsys, monkeypatch):
    from agents.training import lineage

    _, call, names = _x63c_tree(tmp_path)
    cf = tmp_path / "call.json"
    cf.write_text(json.dumps(call))
    log = tmp_path / "launcher.log"
    log.write_text(X63C_LINE + "\n")
    seen = []
    monkeypatch.setattr(lineage, "checkpoint_num_timesteps", lambda p: seen.append(p) or 380000195)
    run = _x63c_seeded(tmp_path / "r", names)
    assert K.main(["pool-seed-check", "--arm", "x63c", "--run-dir", str(run), "--call", str(cf), "--log", str(log),
                   "--stage", str(tmp_path / "no_stage")]) == 0, capsys.readouterr().out
    assert seen == [K.start_node("x63c", call)["path"]]
    run = _x63c_seeded(tmp_path / "s", names[:2])
    assert K.main(["pool-seed-check", "--arm", "x63c", "--run-dir", str(run), "--call", str(cf), "--log", str(log)]) == 1
    assert "missing" in capsys.readouterr().out


# ------------------------------------------------- X63-U (design_x63 §2, PREREG x63_2026-10-29): the X63 treatment
def test_x63u_is_x26cs_recorded_argv_plus_exactly_the_four_lever_tokens_and_the_run_name():
    want = list(X26C_ARGV)
    want[want.index("--run-name") + 1] = "rb_x63u_s2601"
    i = want.index("--seed")                                             # N1-P's slot: after --device, before --seed
    want[i:i] = ["--team-mix", "x63_union_v1@ALL:0.8", "--team-mix-sides", "both"]
    got = K.build_argv("x63u", 2601, _real_production_call())
    assert got == want                                                   # token for token, the order too
    assert got[got.index("--seed") + 1] == "2601"                        # X26c's own seed, unchanged
    rest = got[:i] + got[i + 4:]
    assert len(rest) == len(X26C_ARGV)                                   # without the lever: X26c's argv ...
    assert [j for j, (g, x) in enumerate(zip(rest, X26C_ARGV)) if g != x] == [len(rest) - 1]   # ... but the run name
    assert K.X63U_LEVER == ("--team-mix", "x63_union_v1@ALL:0.8", "--team-mix-sides", "both")
    assert K.X63U_LEVER[1] == f"{K.X63U_CORPUS['corpus']}@{K.X63U_CORPUS['tier']}:0.8"
    assert K.ARM_CORPUS["x63u"] is K.X63U_CORPUS


def test_x63u_places_its_lever_where_n1p_places_its_own():
    call = standin_call()
    u, n = K.build_argv("x63u", 2601, call), K.build_argv("n1p", 3501, call)
    assert u.index("--team-mix") - u.index("--device") == n.index("--team-mix") - n.index("--device") == 2
    assert u.index("--seed") - u.index("--team-mix") == n.index("--seed") - n.index("--team-mix") == 4


@pytest.mark.parametrize("seed", [6301, 6303, 3501, 2602])
def test_x63u_refuses_every_seed_but_2601_and_6302(seed):
    assert K.X63U_SEEDS == (2601, 6302)                     # Stage A + Stage B's speculative seed (AM-X63-BSPEC)
    with pytest.raises(K.KitError, match="not registered"):
        K.build_argv("x63u", seed, standin_call())


def test_x63u_stage_b_seed_differs_from_stage_a_only_by_the_seed_and_the_run_name():
    """AM-X63-BSPEC (PREREG §17): s6302's argv is s2601's with exactly two values changed, at the same pin."""
    call = _real_production_call()
    a, b = K.build_argv("x63u", 2601, call), K.build_argv("x63u", 6302, call)
    assert len(a) == len(b) and [x for x, y in zip(a, b) if x != y] == ["2601", "rb_x63u_s2601"]
    assert [j for j, (x, y) in enumerate(zip(a, b)) if x != y] == [b.index("--seed") + 1, b.index("--run-name") + 1]
    assert (b[b.index("--seed") + 1], b[-1]) == ("6302", "rb_x63u_s6302") and b[-2] == "--run-name"
    assert K.run_name("x63u", 6302) == "rb_x63u_s6302"


def test_x63u_forks_x26_at_380m_as_x63c_does():
    call = _real_production_call()
    s = K.start_node("x63u", call)
    assert s == K.start_node("x63c", call) and s["step"] == 380_000_195 and s["sha256"].startswith("7e0ebe942eaa")
    assert s["path"].endswith("/rb_x26_s2601/checkpoints/checkpoint_380000195_steps.zip")
    assert K.X63C_START is K.X26_380M_START                                           # the alias is the same node
    d = K.describe("x63u", 2601, standin_call())          # the stand-in's start file is absent: no sha to compare
    assert d["delta_text"] == "+100,000,000 steps" and d["behaviour"] == "warn" and d["side"] == "production"
    assert d["parent_run_dir"] == "models/rb_x26_s2601" and d["run_name"] == "rb_x63u_s2601"
    assert d["argv"][d["argv"].index("--steps") + 1] == "480000195"
    want = dict(flags(K.build_argv("x63c", 6302, standin_call())), **{"--team-mix": "x63_union_v1@ALL:0.8",
                                                                      "--team-mix-sides": "both", "--seed": "2601",
                                                                      "--run-name": "rb_x63u_s2601"})
    assert flags(d["argv"]) == want                                     # X63-C's flags + the lever, nothing else


def test_x63u_describe_refuses_a_start_file_whose_sha256_moved(tmp_path):
    _, call, _ = _x63c_tree(tmp_path)
    with pytest.raises(K.KitError, match="the file moved"):
        K.describe("x63u", 2601, call)


def test_x63us_registered_corpus_is_the_committed_one_and_passes_at_its_pin_only(monkeypatch):
    from agents.training.matchup_spec import parse_team_mix
    from main.x35 import batch as B
    from utils.paths import repo_root
    from utils.team_corpora import load_corpus

    c = load_corpus(K.X63U_CORPUS["corpus"], K.X63U_CORPUS["tier"])
    assert (len(c), c.tier_sha256, c.data_sha256) == (K.X63U_CORPUS["n"], K.X63U_CORPUS["tier_sha256"],
                                                      K.X63U_CORPUS["data_sha256"])
    assert parse_team_mix(K.X63U_LEVER[1]) == ("x63_union_v1", "ALL", 0.8)
    ok, line = K.corpus_check("x63u", B.X63U_PIN, str(repo_root()))
    assert ok and "17876 teams" in line and "178760 battles" in line, line
    ok, line = K.corpus_check("x63u", B.X63U_PIN_BASE, str(repo_root()))
    assert not ok and "holds no src/utils/team_corpora/x63_union_v1/manifest.json" in line, line
    monkeypatch.setitem(K.X63U_CORPUS, "data_sha256", None)            # an unset field refuses before the pin is read
    ok, line = K.corpus_check("x63u", B.X63U_PIN, str(repo_root()))
    assert not ok and "PLACEHOLDER" in line and "data_sha256 unset" in line, line


def test_x63u_pool_check_compares_with_x26c_and_never_writes_the_sides_record(tmp_path, capsys):
    models, call, _ = _x63c_tree(tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    cf = tmp_path / "call.json"
    cf.write_text(json.dumps(call))
    for extra in ([], ["--write"]):
        assert K.main(["pool-check", "--arm", "x63u", "--call", str(cf), "--stage", str(stage), *extra]) == 0
        out = capsys.readouterr().out
        assert "PASS" in out and "rb_x26c_s2601's recorded seed (3 snapshot(s)" in out, out
    assert "--write records nothing for x63u" in out and not list(stage.iterdir())
    (models / "rb_x26_s2601" / "snapshots" / "snapshot_000300000000.zip").write_bytes(b"new")
    assert K.main(["pool-check", "--arm", "x63u", "--call", str(cf), "--stage", str(stage), "--write"]) == 1
    assert "extra ['snapshot_000300000000.zip']" in capsys.readouterr().out and not list(stage.iterdir())


def test_x63u_pool_seed_check_reads_x26cs_set_at_the_start_nodes_step(tmp_path, capsys, monkeypatch):
    from agents.training import lineage

    _, call, names = _x63c_tree(tmp_path)
    cf = tmp_path / "call.json"
    cf.write_text(json.dumps(call))
    log = tmp_path / "launcher.log"
    log.write_text(X63C_LINE + "\n")
    seen = []
    monkeypatch.setattr(lineage, "checkpoint_num_timesteps", lambda p: seen.append(p) or 380000195)
    run = _x63c_seeded(tmp_path / "r", names)
    assert K.main(["pool-seed-check", "--arm", "x63u", "--run-dir", str(run), "--call", str(cf), "--log", str(log),
                   "--stage", str(tmp_path / "no_stage")]) == 0, capsys.readouterr().out
    assert seen == [K.start_node("x63u", call)["path"]]
    run = _x63c_seeded(tmp_path / "s", names, fork_step=280000170)       # P*'s step: not X63-U's start
    st, probs = K.check_pool_seed("x63u", str(run), call, X63C_LINE.replace("380000195", "280000170"), 280000170,
                                  names)
    assert st == "FAIL" and any("registered step 380000195" in p for p in probs), probs


# ------------------------------------------------------------------- N4 (PREREG n4_capacity_screen_2026-10-27 §3)
def _tstar_call() -> Dict:
    return toy_call("models/rb_toy_ent_s4002_deep/checkpoints/checkpoint_290000087_steps.zip", 290000087)


def test_n4_c0prime_is_toy_c0_token_for_token_but_seed_and_run_and_n4_adds_only_the_width_lever():
    """PREREG §3: C0' = the banked toy C0's argv at seeds 3641-3643; N4 = C0''s argv + `--grow trunk_ffn_dim=1024`, in
    X47's slot (between `--device cuda` and `--seed`); both +70M to 360,000,087 from T*."""
    call = _tstar_call()
    for seed in (3641, 3642, 3643):
        c0n4 = K.build_argv("toy_c0n4", seed, call)
        n4 = K.build_argv("toy_n4ffn", seed, call)
        x47 = K.build_argv("toy_x47", 3601, call)
        assert c0n4 == [t for t in x47 if t not in K.X47_LEVER][:-4] + ["--seed", str(seed), "--run-name",
                                                                         f"rb_x35t_c0n4_s{seed}"]
        i = c0n4.index("--seed")
        assert n4 == c0n4[:i] + ["--grow", "trunk_ffn_dim=1024"] + c0n4[i:-1] + [f"rb_x35t_n4ffn_s{seed}"]
        assert flags(c0n4)["--steps"] == "360000087" and flags(c0n4)["--behaviour-check"] == "warn"
        assert flags(c0n4)["--model"] == call["pstar"]["path"]
        for arm in ("toy_c0n4", "toy_n4ffn"):
            d = K.describe(arm, seed, call)
            assert d["side"] == "toy" and d["delta_text"] == "+70,000,000 steps"
            assert d["parent_run_dir"] == "models/rb_toy_ent_s4002_deep"
    assert K.ARM_GROWTH["toy_n4ffn"] == "trunk_ffn_dim 256 -> 1024" and "toy_c0n4" not in K.ARM_GROWTH
    for arm in ("toy_c0n4", "toy_n4ffn"):
        with pytest.raises(K.KitError, match="not registered"):
            K.build_argv(arm, 3601, call)                 # N4 is registered at 3641-3643 only (no look 2)


def test_n4_validation_requires_the_width_growth_line_on_n4_and_none_on_c0prime():
    call = _tstar_call()
    base = ("this command would launch\n  role        : FORK of models/rb_toy_ent_s4002_deep\n  +70,000,000 steps\n"
            "  ✓ fork arch : compatible\n  K9(b) check : warn\n  14.74 GiB REQUIRED\n")
    chk = "  K9(b) behaviour check          : warn  (typed)\n"
    grow_dry = "  grow        : DECLARED trunk_ffn_dim 256 -> 1024 (parent from its model_config.json)\n"
    grow_chk = "  declared growth (--grow)       : trunk_ffn_dim 256 -> 1024  (parent from its model_config.json)\n"
    n4, c0n4 = K.describe("toy_n4ffn", 3641, call), K.describe("toy_c0n4", 3641, call)
    assert K.check_validation(n4, base + grow_dry, chk + grow_chk, 0, 0)[0]
    assert not K.check_validation(n4, base, chk, 0, 0)[0]                      # N4 without its growth line
    assert K.check_validation(c0n4, base, chk, 0, 0)[0]
    assert not K.check_validation(c0n4, base + grow_dry, chk + grow_chk, 0, 0)[0]   # C0' must declare none
