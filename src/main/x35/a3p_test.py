"""X35-A3′'s KIT ARMS (the A3 PREREG's §15, Amendment 1; its §15.12 item 1): ``main.x35.a3p``, the arms in
``kit.ARMS``, their stage and pin checks (``main.x35.batch``) and the declared placeholder of an unfinished A3′
fork's final. The draft chain items and the banked transcripts are ``a3p_chain_test.py``'s.

The registration's own files (``a3prime/``: the list of the nine, the six argvs, their transcripts) are the fixed
point; this file pins the kit to them. Nothing here launches, plays a game or touches ``models/``: the run
directories are synthetic and the registered files' hashes are served by a table.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from main.x35 import a3p as A
from main.x35 import batch as B
from main.x35 import kit as K
from main.x35 import x71 as X
from main.x35.kit_test import STAGE, flags, toy_call
from utils.paths import repo_path, repo_root

DIR = repo_path("designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16/a3prime")
SIDE_PIN = "f4b25238def57900c0305bb2a3a5a8f9edaef285"
FORK_SEEDS = (3501, 3502, 3503)
RESP = [f"a3pr_{side}s{s}" for s in FORK_SEEDS for side in ("a3p", "c0")]      # §15.8's order
C0_RESP = [a for a in RESP if a.startswith("a3pr_c0")]
A3P_RESP = [a for a in RESP if a.startswith("a3pr_a3p")]
ORDER = [("a3p", s) for s in FORK_SEEDS] + [(a, 7113) for a in RESP]
FLOOR = 300_000_170
#: an A3′ fork's record as §15.9 asks it (structural fields only)
GOOD_RECORD = {"ent_coef": 0.05, "magnet_kl_coef": 0.0, "batch_size": 2048, "grad_accum_steps": 32,
               "cli_args": {"n_epochs": 10}, "git_hash": B.CE3D_PIN,
               "pin_history": [{"git_hash": B.CE3D_PIN}]}
#: a fork's table rows as the log prints them (the key column is PADDED: a banked A1 fork's log)
ROW_STABLE = "|    stable_fraction                 | 0.36     |"
ROW_NONBOT = "|    nonbot_fraction                 | 0.9      |"


def _real_call() -> dict:
    """The frozen production R's call record (P* = rb_x26_s2601 @280,000,170), as committed."""
    return json.loads((STAGE / "reference_population_production.json").read_text())


def _doc() -> dict:
    return A.load_opponents()


def _models_root() -> str:
    """The models directory the registration was written against, READ from the registered list, never typed."""
    root, run, name = _doc()["control_finals"][0]["path"].rsplit("/", 2)
    assert (run, name) == ("rb_x35_c0_s3501", "final_model.zip") and root.endswith("/models")
    return root


MODELS = _models_root()


@pytest.fixture
def registered_files(monkeypatch):
    """The registered files 'exist' with their registered hashes, without opening ``models/``: the hasher is a table
    over the list's own paths, and ``Path.is_file`` says yes for exactly those paths. ``moved`` overrides one."""
    doc = _doc()
    by_path = {e["path"]: e["sha256"] for e in [*doc["opponents"], *doc["control_finals"], doc["parent"]]}
    real_is_file = Path.is_file
    monkeypatch.setattr(A, "sha256_file", lambda p: by_path[str(p)])
    # under the registered archive only the table answers, so the test never depends on this machine's models/
    monkeypatch.setattr(Path, "is_file", lambda self: str(self) in by_path if str(self).startswith(MODELS + "/")
                        else real_is_file(self))
    return by_path


def _c0_target(seed: int) -> dict:
    e = next(x for x in _doc()["control_finals"] if x["run"] == f"rb_x35_c0_s{seed}")
    return {"run": e["run"], "path": e["path"], "step": e["step"], "sha256": e["sha256"], "standin": False,
            "placeholder": False}


def _final(root: Path, run: str, body: bytes = b"final", record: dict | None = None) -> Path:
    d = root / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(body)
    if record is not None:
        (d / "metadata.json").write_text(json.dumps(record))
    return d / "final_model.zip"


def _visible(dry: str) -> str:
    """The registration's dry runs ran with the card hidden at nice 19 (their two refusals); the launch re-runs them
    visible. Model that one verdict line only."""
    return dry.replace("this command would NOT launch", "this command would launch")


def _has(sha: str) -> bool:
    return subprocess.run(["git", "-C", str(repo_root()), "cat-file", "-e", f"{sha}^{{commit}}"],
                          capture_output=True).returncode == 0


needs_pin = pytest.mark.skipif(not _has(B.CE3D_PIN), reason="CE3D_PIN is not in this object store (fetch the tag)")


# ----------------------------------------------------------------------------------- the registered list of nine
def test_the_registered_list_is_the_one_the_kit_pins_and_names_the_nine_in_spec_order():
    raw = (DIR / "opponents_a3p.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == A.OPPONENTS_SHA256 and repo_path(A.OPPONENTS_FILE) == DIR / "opponents_a3p.json"
    doc = _doc()
    assert A.shape_problems(doc) == [] and doc["schema"] == A.OPPONENTS_SCHEMA
    want = ["rb_x35_r0_s3531"] + [K.run_name(f"x71_{t}", s) for t in ("c0", "x67", "swap", "x70") for s in X.SEEDS]
    assert [e["run"] for e in doc["opponents"]] == want and len(want) == A.N_OPPONENTS == 9
    assert want[0] == K.run_name("r0", 3531)
    assert [e["label"] for e in doc["opponents"]] == [r[len("rb_x35_"):] for r in want]
    assert {e["trained_at_pin"] for e in doc["opponents"][1:]} == {B.CE3D_PIN} and doc["opponents"][0]["trained_at_pin"] == SIDE_PIN
    p = _real_call()["pstar"]
    assert (doc["parent"]["path"], doc["parent"]["step"], doc["parent"]["sha256"]) == (p["path"], p["step"], p["sha256"])
    assert [e["run"] for e in doc["control_finals"]] == [K.run_name("c0", s) for s in FORK_SEEDS]
    assert doc["control_finals"][0]["sha256"] == X.TARGET_SHA256["c0"] and doc["control_finals"][0]["step"] == X.TARGET_STEP["c0"]
    assert [e["run"] for e in doc["excluded"]] == [K.run_name("a3_mx", s) for s in (3511, 3512, 3513)]
    assert A.PIN == B.CE3D_PIN == X.PIN and A.L_RESP == X.L_RESP and A.L_FORK == K.L_PROD


def test_a_moved_or_malformed_list_refuses_every_build(tmp_path):
    doc = json.loads((DIR / "opponents_a3p.json").read_text())
    doc["opponents"][0]["sha256"] = "0" * 64                        # an edit to the registered list: a new amendment
    moved = tmp_path / "opponents_a3p.json"
    moved.write_text(json.dumps(doc))
    with pytest.raises(A.A3PError, match=r"not the registered a3c80909a30e .*the registered list moved"):
        A.load_opponents(str(moved))
    with pytest.raises(A.A3PError, match="is unreadable"):
        A.load_opponents(str(tmp_path / "absent.json"))
    good = _doc()

    def bad(**change):
        d = json.loads(json.dumps(good))
        d.update(change)
        return A.shape_problems(d)

    assert any("names 8 opponents, not 9" in p for p in bad(opponents=good["opponents"][:8]))
    assert any("schema" in p for p in bad(schema="x"))
    assert any("stable_opponents_spec is not" in p for p in bad(stable_opponents_spec="x:y"))
    assert any("control_finals are not" in p for p in bad(control_finals=good["control_finals"][:2]))
    assert any("EXCLUDED run is among the opponents" in p for p in bad(excluded=[{"run": "rb_x35_r0_s3531"}]))
    twice = [dict(good["opponents"][0])] + good["opponents"][:8]
    assert any("label values are not 9 distinct" in p for p in bad(opponents=twice))
    short = [dict(good["opponents"][0], sha256="abc")] + good["opponents"][1:]
    assert any("64-hex sha256" in p for p in bad(opponents=short))


# ------------------------------------------------------------------------------------------------ the main forks
@pytest.mark.parametrize("seed", FORK_SEEDS)
def test_the_kit_builds_the_registered_fork_argv_token_for_token(seed, registered_files):
    """§15.12 item 1: ``kit describe`` reproduces ``a3prime/argv_a3p_s<seed>.txt`` token for token."""
    want = (DIR / f"argv_a3p_s{seed}.txt").read_text().split()
    d = K.describe("a3p", seed, _real_call())
    assert d["argv"] == want and len(want) == 21
    assert d["run_name"] == f"rb_x35_a3p_s{seed}" and d["delta_text"] == "+20,000,000 steps"
    assert d["parent_run_dir"] == f"{MODELS}/rb_x26_s2601" and (d["phase"], d["side"], d["behaviour"]) == (0, "production", "warn")
    assert d["target"] is None and "phase1" not in d
    assert d["argv"][d["argv"].index("--stable-opponents") + 1] == _doc()["stable_opponents_spec"]
    assert K.describe_for_plan("a3p", seed, _real_call(), stage=str(STAGE), models_dir=MODELS)["argv"] == want


def test_the_fork_is_c0s_argv_plus_the_lever_and_nothing_else(registered_files):
    call = _real_call()
    on, off = flags(K.build_argv("a3p", 3502, call)), flags(K.build_argv("c0", 3502, call))
    lever = {"--stable-opponents", "--stable-opponent-selfplay-share", "--stable-opponent-pfsp", "--magnet-kl-coef"}
    assert set(on) - set(off) == lever and not set(off) - set(on)
    assert {k: v for k, v in on.items() if k not in lever | {"--run-name"}} == \
        {k: v for k, v in off.items() if k != "--run-name"}
    assert (on["--stable-opponent-selfplay-share"], on["--stable-opponent-pfsp"], on["--magnet-kl-coef"]) == ("0.4", True, "0")
    assert K.ARMS["a3p"].seeds == FORK_SEEDS and K.ARMS["a3p"].length == 20_000_000


def test_a_moved_or_missing_opponent_refuses_the_fork(registered_files):
    """§15.9: any of the nine resolving to a file whose sha256 is not the list's is VOID: the kit re-hashes all nine
    at every build and refuses, naming the run."""
    call = _real_call()
    path = f"{MODELS}/rb_x35_x71_swap_s7112/final_model.zip"
    registered_files[path] = "f" * 64
    with pytest.raises(K.KitError, match=r"arm a3p: .*§15\.9: an opponent's file is not the registered one \(VOID\): "
                                         r"rb_x35_x71_swap_s7112: final_model.zip has sha256 ffffffffffff, not the "
                                         r"registered 2e7e1b110a3d"):
        K.describe("a3p", 3501, call)
    del registered_files[path]                                      # the file is gone
    with pytest.raises(K.KitError, match="rb_x35_x71_swap_s7112: no final_model.zip under"):
        K.build_argv("a3p", 3501, call)


def test_the_fork_refuses_any_parent_but_the_registered_pstar(registered_files):
    call = _real_call()
    for change, needle in (({"sha256": "0" * 64}, "sha256 000000000000"), ({"step": 280_000_171}, "@280,000,171"),
                           ({"path": call["pstar"]["path"].replace("rb_x26_s2601", "rb_x26c_s2601")}, "rb_x26c_s2601 @")):
        other = dict(call, pstar=dict(call["pstar"], **change))
        with pytest.raises(K.KitError, match=rf"arm a3p: the call record's P\* \(.*{needle}.*is not the registered "
                                             r"parent rb_x26_s2601 @280,000,170 sha256 814823c514fb"):
            K.build_argv("a3p", 3501, other)
    with pytest.raises(K.KitError, match="reads the production call record, got side 'toy'"):
        K.build_argv("a3p", 3501, toy_call())


@pytest.mark.parametrize("seed", [3504, 3505, 3511, 7113])
def test_the_fork_arm_refuses_every_seed_but_its_three(seed):
    with pytest.raises(K.KitError, match=rf"seed {seed} is not registered for a3p \(\[3501, 3502, 3503\]\)"):
        K.describe("a3p", seed, _real_call())


def test_the_fork_spec_follows_the_archive_pstar_sits_in(tmp_path, monkeypatch):
    """A synthetic archive: the spec is ``<archive>/<run>/final_model.zip:<label>`` in the list's order, every file
    hashed for real."""
    doc = json.loads(json.dumps(_doc()))
    for i, e in enumerate(doc["opponents"]):
        z = _final(tmp_path, e["run"], f"opp{i}".encode())
        e["sha256"] = hashlib.sha256(z.read_bytes()).hexdigest()
    spec = A.fork_spec(doc, str(tmp_path))
    assert spec.split(",") == [f"{tmp_path}/{e['run']}/final_model.zip:{e['label']}" for e in doc["opponents"]]
    call = {"side": "production", "pstar": {"path": f"{tmp_path}/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip",
                                            "step": 280_000_170, "sha256": doc["parent"]["sha256"]}}
    assert A.fork_lever(call, doc=doc) == ["--stable-opponents", spec, *A.FORK_LEVER_TAIL]
    (tmp_path / doc["opponents"][4]["run"] / "final_model.zip").write_bytes(b"another file")
    with pytest.raises(A.A3PError, match=rf"{doc['opponents'][4]['run']}: final_model.zip has sha256"):
        A.fork_lever(call, doc=doc)


# ------------------------------------------------------------------------------------------------ the responders
@pytest.mark.parametrize("seed", FORK_SEEDS)
def test_the_kit_builds_the_registered_c0_responder_argv_token_for_token(seed):
    want = (DIR / f"argv_a3pr_c0s{seed}_s7113.txt").read_text().split()
    d = K.describe(f"a3pr_c0s{seed}", 7113, _real_call(), None, _c0_target(seed))
    assert d["argv"] == want and len(want) == 26
    assert d["run_name"] == f"rb_x35_a3pr_c0s{seed}_s7113" and d["delta_text"] == "+5,000,000 steps"
    assert d["parent_run_dir"] == f"{MODELS}/rb_x35_c0_s{seed}"      # a FORK of the target, never of P*
    assert (d["phase"], d["side"], d["behaviour"]) == (A.RESP_PHASE, "production", "warn") and "phase1" not in d


def test_the_responder_argv_is_x71s_builder_with_the_target_as_its_argument():
    """§15.4: "X71's argv exactly". The six arms and X71's own share ONE builder; only the seed and the run name
    differ from X71's responder of the same final."""
    call, t = _real_call(), _c0_target(3501)
    ours = K.build_argv("a3pr_c0s3501", 7113, call, None, t)
    x71s = K.build_argv("x71_c0", 7111, call, None, dict(t))
    assert ours == X.responder_argv(t, 7113, run_name="rb_x35_a3pr_c0s3501_s7113")
    assert x71s == X.responder_argv(t, 7111, run_name="rb_x35_x71_c0_s7111")
    a, b = flags(ours), flags(x71s)
    assert {k for k in a if a[k] != b[k]} == {"--seed", "--run-name"} and list(a) == list(b)
    assert (a["--ent-coef"], a["--magnet-kl-coef"], a["--fork-lr"], a["--fork-lr-freeze"]) == ("0.05", "0", "5.6e-05", True)
    t2 = {"run": "rb_x35_a3p_s3502", "path": "/m/rb_x35_a3p_s3502/final_model.zip", "step": 300_061_000,
          "placeholder": False}
    argv = K.build_argv("a3pr_a3ps3502", 7113, call, None, t2)
    assert argv[argv.index("--model") + 1] == argv[argv.index("--exploiter") + 1] == t2["path"]
    assert argv[argv.index("--steps") + 1] == "305061000" and argv[-1] == "rb_x35_a3pr_a3ps3502_s7113"


def test_the_six_responder_arms_are_the_registered_names_at_seed_7113_only():
    assert list(A.RESPONDER_ARMS) == RESP == list(B.A3PR_ARMS)
    assert [K.run_name(a, 7113) for a in RESP] == [
        "rb_x35_a3pr_a3ps3501_s7113", "rb_x35_a3pr_c0s3501_s7113", "rb_x35_a3pr_a3ps3502_s7113",
        "rb_x35_a3pr_c0s3502_s7113", "rb_x35_a3pr_a3ps3503_s7113", "rb_x35_a3pr_c0s3503_s7113"]
    for arm in RESP:
        a = K.ARMS[arm]
        assert (a.side, a.length, a.seeds, a.phase, a.behaviour) == ("production", 5_000_000, (7113,), A.RESP_PHASE, "warn")
        side, tseed = A.target_of(arm)
        assert A.target_run(arm) == K.run_name(side, tseed)         # the target is the kit's own run of that arm
    # 7113 is used by no other kit arm (§15.4: "used by no run and no kit arm")
    assert not [n for n, a in K.ARMS.items() if 7113 in a.seeds and n not in RESP]
    for arm, seed in (("a3pr_c0s3501", 7111), ("a3pr_c0s3501", 7112), ("a3pr_a3ps3503", 3503), ("a3pr_c0s3502", 3531)):
        with pytest.raises(K.KitError, match=rf"seed {seed} is not registered for {arm} \(\[7113\]\)"):
            K.describe(arm, seed, _real_call(), None, _c0_target(3501))


def test_a_responder_needs_its_own_target():
    call = _real_call()
    with pytest.raises(K.KitError, match="is an A3′ responder: it needs its target final"):
        K.build_argv("a3pr_c0s3501", 7113, call)
    with pytest.raises(K.KitError, match="a3pr_c0s3501: its target is rb_x35_c0_s3501, not 'rb_x35_c0_s3502'"):
        K.build_argv("a3pr_c0s3501", 7113, call, None, _c0_target(3502))
    with pytest.raises(K.KitError, match="reads the production call record, got side 'toy'"):
        K.build_argv("a3pr_c0s3501", 7113, toy_call(), None, _c0_target(3501))
    with pytest.raises(K.KitError, match="is not an A3′ responder"):
        K.a3p_target("a3p", 3501, call, models_dir="/nowhere")
    with pytest.raises(A.A3PError, match="is not an A3′ responder arm"):
        A.target_of("x71_c0")


def test_a_banked_c0_target_is_judged_by_the_lists_hash_and_step_and_never_takes_a_placeholder(tmp_path, monkeypatch):
    call, md = _real_call(), str(tmp_path)
    for arm in C0_RESP:
        with pytest.raises(A.A3PError, match="is BANKED .*it takes no placeholder"):
            A.placeholder_target(arm, md, FLOOR)
        for plan in (False, True):
            with pytest.raises(K.KitError, match="no final_model.zip under") as exc:
                K.a3p_target(arm, 7113, call, models_dir=md, plan=plan)
            assert "placeholder" not in str(exc.value)
    z = _final(tmp_path, "rb_x35_c0_s3502", b"not the registered file")
    monkeypatch.setattr(K, "_final_step", lambda p: 300_061_805)
    with pytest.raises(K.KitError, match=r"not the registered 7e9a9890e2b3 .*§15\.13 item 3: the file moved"):
        K.a3p_target("a3pr_c0s3502", 7113, call, models_dir=md, plan=True)
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    monkeypatch.setattr(A, "sha256_file", lambda p: "7e9a9890e2b397de6d8b87588c597d7f53e39b84efd3d1080305f77dbf22feec")
    got = K.a3p_target("a3pr_c0s3502", 7113, call, models_dir=md)
    assert got == {"run": "rb_x35_c0_s3502", "path": str(z.resolve()), "step": 300_061_805, "sha256": got["sha256"],
                   "standin": False, "placeholder": False} and got["sha256"] != sha
    monkeypatch.setattr(K, "_final_step", lambda p: 300_061_806)
    with pytest.raises(K.KitError, match=r"final at 300,061,806, not the registered 300,061,805"):
        K.a3p_target("a3pr_c0s3502", 7113, call, models_dir=md)


def test_an_unfinished_forks_target_is_a_placeholder_under_plan_only(tmp_path, capsys):
    """An A3′ final does not exist until its fork ends. A launch describe REFUSES; ``arm_chain plan``'s
    (``describe --plan``) builds the argv from the DECLARED PLACEHOLDER and says so (X71's pattern for X70)."""
    call, md = _real_call(), str(tmp_path)
    assert FLOOR == call["pstar"]["step"] + A.L_FORK
    for arm in A3P_RESP:
        run = A.target_run(arm)
        with pytest.raises(K.KitError, match=rf"{run}: no final_model.zip under .*`describe --plan` builds it from a "
                                             r"declared placeholder, never a launch"):
            K.a3p_target(arm, 7113, call, models_dir=md)
        t = K.a3p_target(arm, 7113, call, models_dir=md, plan=True)
        assert t == {"run": run, "path": str(tmp_path.resolve() / run / "final_model.zip"), "step": FLOOR,
                     "sha256": A.PLACEHOLDER_SHA, "standin": False, "placeholder": True}
        d = K.describe_for_plan(arm, 7113, call, stage=str(STAGE), models_dir=md)
        assert d["phase1"]["mode"] == A.PLACEHOLDER_MODE == "TARGET-PLACEHOLDER" and run in d["phase1"]["note"]
        argv = d["argv"]
        assert argv[argv.index("--steps") + 1] == str(FLOOR + 5_000_000) == "305000170"
        assert argv[argv.index("--model") + 1] == argv[argv.index("--exploiter") + 1] == t["path"]
        assert d["parent_run_dir"] == str(tmp_path.resolve() / run)
        # a placeholder is never a launch argv
        with pytest.raises(K.KitError, match="a PLACEHOLDER target is for planning only, never a launch argv"):
            K.build_argv(arm, 7113, call, None, t)
        with pytest.raises(A.A3PError, match="for planning only"):
            A.build_responder_argv(arm, 7113, t, run_name=K.run_name(arm, 7113))
    assert len(A.PLACEHOLDER_SHA) != 64 and A.PLACEHOLDER_SHA.startswith("<")      # a marker, never a hash
    # the CLI, as the launch script (no --plan) and the chain's plan call it
    base = ["describe", "--arm", "a3pr_a3ps3501", "--seed", "7113", "--models-dir", md, "--call",
            str(STAGE / "reference_population_production.json")]
    capsys.readouterr()
    assert K.main(base + ["--field", "argv"]) == 2
    got = capsys.readouterr()
    assert got.out == "" and "REFUSED" in got.err
    assert K.main(base + ["--plan", "--stage", str(STAGE), "--field", "run_name"]) == 0


def test_a_finished_forks_final_is_judged_by_its_own_record(tmp_path, monkeypatch):
    """Once the fork's final exists the SAME call judges it in full, with or without ``plan``: its registered length
    and §15.9's record rows. A VOID fork is never a responder's target, and no placeholder is left to fall back to."""
    call, md, arm, run = _real_call(), str(tmp_path), "a3pr_a3ps3501", "rb_x35_a3p_s3501"
    step = [FLOOR + 61_000]
    monkeypatch.setattr(K, "_final_step", lambda p: step[0])

    def judged(plan: bool = False) -> dict:
        return K.a3p_target(arm, 7113, call, models_dir=md, plan=plan)

    z = _final(tmp_path, run, record=GOOD_RECORD)
    want = {"run": run, "path": str(z.resolve()), "step": step[0], "sha256": hashlib.sha256(z.read_bytes()).hexdigest(),
            "standin": False, "placeholder": False}
    assert judged() == want == judged(plan=True)
    d = K.describe_for_plan(arm, 7113, call, stage=str(STAGE), models_dir=md)
    assert "phase1" not in d and d["argv"][d["argv"].index("--steps") + 1] == str(step[0] + 5_000_000)
    assert K.describe(arm, 7113, call, None, want)["argv"] == d["argv"]             # now a launch argv
    for change, needle in (({"ent_coef": 0.0}, r"recorded ent_coef 0.0, not 0.05"),
                           ({"ent_coef": None}, r"recorded ent_coef None, not 0.05"),
                           ({"magnet_kl_coef": 0.05}, r"recorded magnet_kl_coef 0.05, not 0"),
                           ({"magnet_kl_coef": None}, r"recorded magnet_kl_coef None, not 0"),
                           ({"cli_args": {"n_epochs": 5}}, r"recorded n_epochs 5, not 10"),
                           ({"grad_accum_steps": 16}, r"batch_size 2048 x grad_accum_steps 16 is not the effective "
                                                      r"batch 65,536"),
                           ({"pin_history": [{"git_hash": SIDE_PIN}]}, r"recorded pin\(s\) \['f4b25238def5'\], not "
                                                                       r"only 9e97cad5709d"),
                           ({"git_hash": None, "pin_history": []}, r"recorded pin\(s\) none, not only 9e97cad5709d")):
        _final(tmp_path, run, record=dict(GOOD_RECORD, **change))
        for plan in (False, True):
            with pytest.raises(K.KitError, match=needle + r" \(.*§15\.9\)"):
                judged(plan)
    (tmp_path / run / "metadata.json").unlink()
    with pytest.raises(K.KitError, match="metadata.json is unreadable"):
        judged(plan=True)
    _final(tmp_path, run, record=GOOD_RECORD)
    step[0] = FLOOR - 1
    with pytest.raises(K.KitError, match=r"final at 300,000,169 < 300,000,170 \(the fork did not reach its registered "
                                         r"length\)"):
        judged(plan=True)


# ------------------------------------------------------------------------------------------ the stage and the pin
def _fill_fp32(stage: Path, sha: str = "c" * 40) -> None:
    (stage / B.SIDE_REQUIRED_FILE.format(side="production")).write_text(f"# header\n\n{sha} FP32_ALT the fp32 build\n")


SECTION = f"{A.SECTION_HEADING}\n\n{A.SECTION_STATUS}, blind.**\n\n### 15.1 Why\n"


def test_the_stage_admits_the_nine_registered_forks_only_while_section_15_is_the_registration(tmp_path, monkeypatch):
    """§15.12 item 1: each arm is allowed by ``stage-check`` only while §15 is in the checkout, and A3's own ``a3``
    arm stays PENDING (no phase-1 record will ever exist)."""
    stage = tmp_path / "stage"
    (stage / B.READS_DIR).mkdir(parents=True)
    st = str(stage)
    prereg = tmp_path / "a3" / "PREREG.md"
    monkeypatch.setattr(A, "A3P_PREREG", str(prereg))               # absolute: repo_path() returns it unchanged
    monkeypatch.setattr(B, "A3_PREREG", str(prereg))
    assert [f for _, forks in B.A3P_STAGES for f in forks] == ORDER
    assert [n for n, _ in B.A3P_STAGES] == ["A3P", "A3PR"]
    assert B.stage_status(st, "a3p", 3501)[0] == B.PENDING                      # AM-8: no FP32_ALT named
    _fill_fp32(stage)
    status, why = B.stage_status(st, "a3p", 3501)
    assert status == B.PENDING and "is not in this checkout yet" in why, why
    prereg.parent.mkdir()
    prereg.write_text("# X35-A3\n\n## 14. What this file does NOT do\n")      # A3 as first registered: no §15
    for arm, seed in ORDER:
        status, why = B.stage_status(st, arm, seed)
        assert status == B.PENDING and "holds no §15 (Amendment 1, A3′) yet" in why, why
    # §15's heading with its status line rewritten (withdrawn / superseded): not the registered amendment
    prereg.write_text(f"# X35-A3\n\n{A.SECTION_HEADING}\n\n**Status: WITHDRAWN 2026-12-09.**\n")
    status, why = B.stage_status(st, "a3pr_c0s3501", 7113)
    assert status == B.PENDING and "no longer carries the status line" in why, why
    # the status line of ANOTHER section does not stand in for §15's
    prereg.write_text(f"# X35-A3\n\n{A.SECTION_HEADING}\n\ntext\n\n## 16. Later\n\n{A.SECTION_STATUS}.**\n")
    assert B.stage_status(st, "a3p", 3502)[0] == B.PENDING
    prereg.write_text("# X35-A3\n\n" + SECTION)
    for arm, seed in ORDER:
        status, why = B.stage_status(st, arm, seed)
        name = "A3P" if arm == "a3p" else "A3PR"
        assert status == B.ALLOWED and f"(stage {name}, {A.TAG} registered in this checkout)" in why, why
    for arm, seed in (("a3p", 3504), ("a3p", 3505), ("a3pr_c0s3501", 7111), ("a3pr_a3ps3502", 7112),
                      ("a3pr_c0s3503", 3503)):
        status, why = B.stage_status(st, arm, seed)
        assert status == B.REFUSED and "its seeds for" in why and "no fourth fork, no second responder seed" in why, why
    # A3's own phase-2 arm: PENDING on a record that will never exist, with §15 present
    for seed in FORK_SEEDS:
        status, why = B.stage_status(st, "a3", seed)
        assert status == B.PENDING and "waits for the phase-1 record phase1_a3.json" in why, why


def test_the_committed_prereg_carries_section_15_and_the_stage_holds_no_phase_1_record():
    assert A.A3P_PREREG == B.A3_PREREG and A.registration_problem() is None
    text = repo_path(A.A3P_PREREG).read_text()
    assert text.count(A.SECTION_HEADING) == 1 and text.count(A.SECTION_STATUS) == 1
    assert B.CE3D_PIN in text and "opponents_a3p.json" in text
    assert not (STAGE / B.A3_PHASE1_FILE).exists()                  # so A3's `a3` arm stays PENDING
    assert not [p.name for p in DIR.rglob("*") if p.name.upper().startswith(("GO", "NO_GO", "VERDICT"))]


def test_the_forks_are_side_pinned_and_the_responders_are_judged_like_x71s():
    assert B.A3P_ARMS == ("a3p",) and set(B.A3P_ARMS) <= set(B.SIDE_PINNED_ARMS)
    assert not set(RESP) & set(B.SIDE_PINNED_ARMS)
    arms = set(RESP) | {"a3p"}
    assert not arms & set(B.PREREG_GATED_ARMS) and not arms & set(B.READ_LABEL) and not arms & set(B.A3_ARMS)
    assert not {a for _, forks in B.STAGES + B.A3_STAGES + B.X71_STAGES for a, _ in forks} & arms
    assert set(RESP) <= K.NO_POOL_ARMS and "a3p" not in K.NO_POOL_ARMS    # the fork self-plays: its pool IS seeded
    plain, with_readers = B.side_pinned_run_names(), B.side_pinned_run_names(readers=True)
    assert {n: v for n, v in plain.items() if v[0] in arms} == {f"rb_x35_a3p_s{s}": ("a3p", s) for s in FORK_SEEDS}
    assert {n: v for n, v in with_readers.items() if v[0] in RESP} == {K.run_name(a, 7113): (a, 7113) for a in RESP}
    assert B.side_of_run("rb_x35_a3pr_c0s3501_s7113") == "production"
    assert K.check_pool_seed("a3pr_c0s3501", "/nowhere", _real_call(), "", None) == ("PASS", [])
    assert K.check_pool_seed("a3p", "/nowhere", _real_call(), "", None)[0] == K.PENDING


def test_every_arm_trains_at_the_ce3d_pin_under_section_15():
    assert B.ARM_PINS["a3p"] == B.CE3D_PIN and B.ARM_PIN_AMENDMENT["a3p"] == "A3 PREREG §15.3"
    for arm in RESP:
        assert B.ARM_PINS[arm] == B.CE3D_PIN and B.ARM_PIN_AMENDMENT[arm] == "A3 PREREG §15.4"
    assert "a3" not in B.ARM_PINS and "a3_mx" not in B.ARM_PINS    # A3's own arms stay at the side pin
    assert B.ARM_PIN_AMENDMENT["x71_c0"] == "X71 PREREG §3" and B.ARM_PIN_AMENDMENT["x70"] == "X70 PREREG §3"


@needs_pin
def test_the_pin_check_passes_the_training_pin_and_refuses_every_other():
    root = str(repo_root())
    for arm, am in (("a3p", "A3 PREREG §15.3"), ("a3pr_a3ps3501", "A3 PREREG §15.4"), ("a3pr_c0s3503", "A3 PREREG §15.4")):
        ok, lines = B.arm_pin_check(arm, B.CE3D_PIN, SIDE_PIN, root)
        assert ok and lines[0].startswith(f"{am}: ") and "exactly the 3 enumerated path(s)" in lines[0], lines
        for pin in (SIDE_PIN, B.CE3D_MAGNET_PIN):   # the plain production pin (C0's); the first CE-3d pin
            ok, lines = B.arm_pin_check(arm, pin, SIDE_PIN, root)
            assert not ok and lines[0].startswith(f"{am}: "), lines
            assert f"{arm} (an arm at the CE-3d training pin) launches only at CE3D_PIN" in lines[0], lines


# -------------------------------------------------------------------------- the registration's own transcripts
@pytest.mark.parametrize("arm,seed,stem,parent,gib", [
    ("a3p", 3501, "a3p_s3501", "rb_x26_s2601", "28.42"), ("a3p", 3503, "a3p_s3503", "rb_x26_s2601", "28.42"),
    ("a3pr_c0s3501", 7113, "a3pr_c0s3501_s7113", "rb_x35_c0_s3501", "25.36"),
    ("a3pr_c0s3502", 7113, "a3pr_c0s3502_s7113", "rb_x35_c0_s3502", "25.36")])
def test_the_verdict_passes_the_banked_transcripts_once_the_card_is_visible(arm, seed, stem, parent, gib,
                                                                           registered_files, monkeypatch):
    """``kit validate-run`` on §15.11's transcripts: PASS with the dry run's verdict line visible, FAIL as banked
    (exit 3, the registering shell's two refusals). The typed production-valued flags are the arm's own
    (``ARM_TYPED_AT_PRODUCTION``); undeclared, a production arm that types them fails."""
    dry, chk = (DIR / f"dryrun_{stem}.txt").read_text(), (DIR / f"checkargs_{stem}.txt").read_text()
    target = _c0_target(int(arm[-4:])) if arm != "a3p" else None
    d = K.describe(arm, seed, _real_call(), None, target)
    ok, line = K.check_validation(d, _visible(dry), chk, 0, 0)
    assert ok, line
    assert f"role=[FORK of {MODELS}/{parent}]" in line and f"gib=[{gib}]" in line and "k9b=[warn]" in line
    ok, line = K.check_validation(d, dry, chk, 0, 3)
    assert not ok and "dryrun=3" in line and "does not say 'would launch' exactly once" in line
    monkeypatch.setattr(K, "ARM_TYPED_AT_PRODUCTION", {})
    ok, line = K.check_validation(d, _visible(dry), chk, 0, 0)
    assert not ok and "types --magnet-kl-coef but the arm declares no typed magnet_kl_coef" in line, line


def test_the_typed_production_flags_are_declared_for_a3p_and_its_responders():
    assert K.ARM_TYPED_AT_PRODUCTION["a3p"] == ("--magnet-kl-coef",)
    for arm in RESP:
        assert K.ARM_TYPED_AT_PRODUCTION[arm] == ("--ent-coef", "--magnet-kl-coef")
    assert set(K.ARM_TYPED_AT_PRODUCTION) == set(X.X71_ARMS) | set(RESP) | {"a3p"}


# --------------------------------------------------------------------- the banner, the first table, the hash check
def test_the_fork_banner_is_the_pins_line_for_the_nine_each_piloting_its_own_pin():
    """§15.3: all nine, in spec order, each with the ``pilots ITS OWN pin`` suffix, at 40 % and the 80 % mastery bar
    (the format string at the pin; the form A1's forks printed with eight opponents at 50 %)."""
    b = A.fork_banner()
    assert b.startswith("[STABLE] 9 cross-run opponent(s): ext_r0_s3531 [pilots ITS OWN pin: 9eb3abdc52876a63.txt], "
                        "ext_x71_c0_s7111 [pilots ITS OWN pin: 9eb3abdc52876a63.txt], ext_x71_c0_s7112 [")
    assert b.endswith(" — eval greedy; training ≤40% of self-play until mastered (win_rate ≥ 80%)")
    assert b.count("[pilots ITS OWN pin: 9eb3abdc52876a63.txt]") == 9
    labels = [x.split(" [")[0] for x in b.split(": ", 1)[1].rsplit(" — ", 1)[0].split("], ")]
    assert labels == [e["eval_label"] for e in _doc()["opponents"]]
    from main.x35 import ge

    assert ge.offense_teams().split(",")[0].endswith("/" + A.BANNER_PIN_FILE)   # the first of the five offense files
    assert A.responder_banner("a3pr_a3ps3502") == ("[EXPLOITER] training vs ext_rb_x35_a3p_s3502 as the SOLE opponent "
                                                   "every episode")


def test_the_first_table_rows_are_matched_as_padded_rows_never_as_a_literal():
    """§15.3's ``stable_fraction | 0.36`` and ``nonbot_fraction | 0.9``: the log pads the key column, so the
    registered text is not a substring of a healthy fork's log. The FIRST logged value decides."""
    healthy = f"noise\n{ROW_NONBOT}\n|    other                           | 1        |\n{ROW_STABLE}\n"
    assert "stable_fraction | 0.36" not in healthy                  # the literal a grep -F would look for
    assert A.first_table_check(healthy) == ("PASS", ["stable_fraction | 0.36: as registered",
                                                      "nonbot_fraction | 0.9: as registered"])
    later = healthy + ROW_STABLE.replace("0.36", "0.32")            # a mastery later: REPORTED, never VOID
    assert A.first_table_check(later)[0] == "PASS"
    status, lines = A.first_table_check(healthy.replace("0.36    ", "0.45    "))   # A1's share 0.5
    assert status == "FAIL" and "stable_fraction: first logged 0.45, not 0.36" in lines[0]
    status, lines = A.first_table_check(healthy.replace("| 0.9      |", "| 1        |"))
    assert status == "FAIL" and "nonbot_fraction: first logged 1, not 0.9" in lines[1]
    assert A.first_table_check(healthy.replace("0.36    ", "0.360   "))[0] == "FAIL"   # text, no tolerance (rule 8)
    assert A.first_table_check("no table yet\n") == ("PENDING", ["stable_fraction: not logged yet",
                                                                  "nonbot_fraction: not logged yet"])
    assert A.first_table_check(ROW_NONBOT + "\n")[0] == "PENDING"
    assert A.first_table_check(ROW_STABLE.replace("0.36", "0.45") + "\n")[0] == "FAIL"   # a FAIL beats a PENDING


def test_the_first_table_verb_exits_by_status(tmp_path, capsys):
    log = tmp_path / "launcher_child.full.log"
    log.write_text(f"{ROW_NONBOT}\n")
    assert A.main(["first-table", "--log", str(log)]) == 3
    log.write_text(f"{ROW_NONBOT}\n{ROW_STABLE}\n")
    assert A.main(["first-table", "--log", str(tmp_path / "absent.log"), "--log", str(log)]) == 0
    log.write_text(f"{ROW_NONBOT}\n{ROW_STABLE.replace('0.36', '0.45')}\n")
    assert A.main(["first-table", "--log", str(log)]) == 1
    assert "first-table: FAIL" in capsys.readouterr().out


def test_the_hash_check_names_every_file_and_fails_on_one_moved_or_missing(tmp_path, capsys):
    """§15.13 item 3: P*, C0 s3501-s3503 and the nine opponents hash to the list: 13 files, one line each."""
    doc = json.loads(json.dumps(_doc()))
    par = doc["parent"]
    ck = tmp_path / par["run"] / "checkpoints"
    ck.mkdir(parents=True)
    (ck / "checkpoint_280000170_steps.zip").write_bytes(b"pstar")
    par["sha256"] = hashlib.sha256(b"pstar").hexdigest()
    for i, e in enumerate([*doc["control_finals"], *doc["opponents"]]):
        z = _final(tmp_path, e["run"], f"file{i}".encode())
        e["sha256"] = hashlib.sha256(z.read_bytes()).hexdigest()
    call = {"side": "production", "pstar": {"path": str(ck / "checkpoint_280000170_steps.zip"), "step": par["step"],
                                            "sha256": par["sha256"]}}
    ok, lines = A.hash_check(str(tmp_path), call, doc)
    assert ok and len(lines) == 15 and lines[0] == "the call record's P* is the registered parent"
    assert lines[-1].startswith("13 file(s) against ") and lines[-1].endswith("ALL MATCH")
    assert sum(x.startswith("ok  : opponent ") for x in lines) == 9 and sum(x.startswith("ok  : C0 final ") for x in lines) == 3
    (tmp_path / "rb_x35_c0_s3503" / "final_model.zip").write_bytes(b"moved")
    (tmp_path / "rb_x35_r0_s3531" / "final_model.zip").unlink()
    ok, lines = A.hash_check(str(tmp_path), dict(call, pstar=dict(call["pstar"], step=1)), doc)
    assert not ok and lines[-1].endswith("NOT ALL MATCH") and lines[0].startswith("FAIL: the call record's P*")
    assert any(x.startswith("FAIL: C0 final rb_x35_c0_s3503/final_model.zip: sha256 ") for x in lines)
    assert any("FAIL: opponent rb_x35_r0_s3531/final_model.zip: sha256 MISSING, not the registered" in x for x in lines)
    assert sum(x.startswith("FAIL") for x in lines) == 3
    # the verb reads the REGISTERED list: an empty archive fails every file, exit 1
    capsys.readouterr()
    assert A.main(["hash-check", "--models-dir", str(tmp_path / "empty")]) == 1
    assert capsys.readouterr().out.count("MISSING") == 13
