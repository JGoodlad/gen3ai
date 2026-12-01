"""E′'s driver (``main.a3p.eprime``): the restated protocol against §15.4, X71's reader and X72's probe; the plan
over a synthetic archive; X71's banked cell reused by hash; every responder guard alone; the lanes; the driver with
a recorded runner; the read handed to the rule. No game is played and nothing touches ``models/``."""
from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import best_response_gap as E
from main.a3p import decide as D
from main.a3p import eprime as EP
from main.a3p import units as U
from main.a3p.units_test import DIR, make_fork, world  # noqa: F401  (world is a fixture)
from main.x35 import a3p as K
from main.x72 import probe as XP
from utils.hashing import sha256_file
from utils.paths import repo_path

RECORD = repo_path(XP.X71_RECORD)
#: the stand-in C0 s3501 final of ``world`` (its bytes are fixed, so its sha256 is)
FAKE_C0_SHA = hashlib.sha256(b"c0 final 3501").hexdigest()


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    """A scratch copy of X71's record in which the banked ``c0__k0`` chunk names the STAND-IN C0 s3501 final (and
    is re-listed), so the registered plan can reuse it in the synthetic archive. Read-only for the tests."""
    rec = tmp_path_factory.mktemp("x71") / "record"
    shutil.copytree(RECORD / "read" / "ledger", rec / "read" / "ledger")
    for name in ("x71_verdict_read2.json", "plan_read2.json", "play_commit"):
        shutil.copy(RECORD / "read" / name, rec / "read" / name)
    shutil.copy(RECORD / "SHA256SUMS", rec / "SHA256SUMS")
    f = rec / EP.X71_CHUNK
    chunk = json.loads(f.read_text())
    chunk.update(sha256=FAKE_C0_SHA, target_sha256=FAKE_C0_SHA)
    f.write_text(json.dumps(chunk))
    relist(rec, EP.X71_CHUNK)
    return rec


def relist(rec: Path, rel: str) -> None:
    lines = [(f"{sha256_file(rec / rel)}  {rel}" if ln.split()[1] == rel else ln)
             for ln in (rec / "SHA256SUMS").read_text().splitlines()]
    (rec / "SHA256SUMS").write_text("\n".join(lines) + "\n")


_TEAMS: list = []


def team_paths() -> list:
    """The five team files X71's cells were played on (read from its record once)."""
    if not _TEAMS:
        _TEAMS.extend(XP.banked()["team_paths"])
    return list(_TEAMS)


def responder(models: Path, t: str, f: U.Final, **edit) -> Path:
    """A stand-in finished responder of target ``t`` with the registered record; ``edit`` overrides one field."""
    d = models / U.responder_run(t)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"responder {t}".encode())
    if not edit.get("final", True):
        (d / "final_model.zip").unlink()
    parent = {"sha256": edit.get("parent", f.sha256)}
    if edit.get("parent", 0) is None:
        parent = {}
    md = {"num_timesteps": edit.get("step", f.step + 5_000_000 + 19_000), "ent_coef": edit.get("ent", 0.05),
          "magnet_kl_coef": edit.get("magnet", 0.0),
          "cli_args": {"seed": edit.get("cli_seed", 7113), "fork_lr": edit.get("fork_lr", 5.6e-05),
                       "fork_lr_freeze": edit.get("freeze", True)},
          "pin_history": [{"git_hash": p} for p in edit.get("pins", [K.PIN])],
          "lineage": {"role": "exploiter", "fork_parent": parent}}
    (d / "metadata.json").write_text(json.dumps(md))
    rec = {"target_file": edit.get("target_file", f.path), "fork_step": edit.get("fork_step", f.step),
           "archetype": edit.get("archetype", "offense"), "teams": edit.get("teams", team_paths())}
    (d / "exploiter_record.json").write_text(json.dumps(rec))
    return d


def _read_exploiter(ref, _teamsets):
    f = Path(ref) / "exploiter_record.json"
    if not f.is_file():
        raise E.RunReadError(f"{Path(ref).name}: no record")
    return SimpleNamespace(run=Path(ref).name, membership="exact", **json.loads(f.read_text()))


@pytest.fixture()
def ready(world, record, monkeypatch):  # noqa: F811
    """``world`` with the six responders finished: ``.models``, ``.record``, ``.finals`` (tag -> Final)."""
    monkeypatch.setattr(E, "read_exploiter", _read_exploiter)
    monkeypatch.setattr(E, "load_teamsets", lambda path=None: {})
    finals = {t: U.target(*U.side_seed(t), models_dir=world.models) for t in U.TAGS}
    for t, f in finals.items():
        responder(world.models, t, f)
    return SimpleNamespace(models=world.models, doc=world.doc, record=record, finals=finals, tmp=world.tmp)


class Runner:
    """``subprocess.run`` recorded: git answers for the play checkout, and the player's command banks a chunk whose
    win rate is ``rates[(tag, cell)]`` (``rc[(tag, cell)]`` is its exit code instead; ``lost[...]`` unfinished
    games a team)."""

    def __init__(self, head=EP.PLAY_COMMIT, dirty="", rates=None, rc=None, lost=None, write=True, transport="rust_eval"):
        self.head, self.dirty, self.rates, self.rc, self.lost, self.write = head, dirty, rates or {}, rc or {}, \
            lost or {}, write
        self.transport, self.played = transport, []

    def __call__(self, argv, **kw):
        if argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout=(self.head + "\n") if "rev-parse" in argv else self.dirty)
        w = json.loads(Path(argv[argv.index("--want") + 1]).read_text())
        key = (w["target_tag"], w["cell"])
        self.played.append((key, argv, kw))
        rc = self.rc.get(key, 0)
        if rc == 0 and self.write:
            n = w["games_per_team"]
            fin = n - self.lost.get(key, 0)
            default = 0.5225 if key[1] == "k0" else (0.545 if key[0].startswith("a3p") else 0.58)
            wins = round(self.rates.get(key, default) * fin)
            counts = {t[1]: {"wins": wins, "losses": fin - wins, "finished": fin, "attempted": n, "ties": 0}
                      for t in w["teams"]}
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps(dict(
                w, counts=counts, transport=self.transport, game_rows={})))
        return SimpleNamespace(returncode=rc)


@pytest.fixture()
def venue(ready):
    play = ready.tmp / "play"
    (play / "src").mkdir(parents=True)

    def drive(run, work="work", **kw):
        return EP.drive(play, ready.tmp / work, models_dir=ready.models, record=ready.record, run=run, py="PY",
                        cpus="5-7", **kw)

    return SimpleNamespace(drive=drive, play=play, work=ready.tmp / "work", **vars(ready))


ALL = [(t, c) for t in U.TAGS for c in EP.CELLS]
PLAYED = [tc for tc in ALL if tc != EP.REUSED]


# -------------------------------------------------------------------------------------- the restated protocol
def test_the_protocol_is_section_15_4s_x71s_and_the_probes():
    text = " ".join((DIR / "PREREG.md").read_text().split())
    assert ("greedy against greedy on the Rust eval core on CPU, seed 20261020, the same teams and deals in every "
            f"cell, at X71's play commit `{EP.PLAY_COMMIT}`") in text
    assert ("**C0 s3501's `k0` is X71's banked cell, reused, never replayed** (same target, engine, seed, teams and "
            "count); every other cell is new: five `k0` (40,000 games) and six responder cells (24,000), 64,000 "
            "games") in text
    assert "**seed 7113** for all six, pin `9e97cad5` for all six" in text
    assert EP.PLAY_COMMIT == (RECORD / "read" / "play_commit").read_text().strip() == XP.banked()["play_commit"]
    assert (EP.READ_SEED, EP.G, EP.G0, EP.N_TEAMS, EP.REGIME) == (XP.READ_SEED, XP.G, XP.G0, XP.N_TEAMS, XP.REGIME)
    assert (EP.RESP_SEED, EP.FORK_LR, K.PIN) == (7113, float(XP.FORK_LR), XP.PIN) and K.L_RESP == XP.L_RESP
    assert (EP.MEM_GB, EP.CHUNK_MAX_S, EP.REHEARSAL_MAX_S) == (XP.MEM_GB, XP.CHUNK_MAX_S, 1800)
    assert EP.PLAYER == repo_path("src", "main", "x72", "probe_play.py") and EP.PLAYER.is_file()
    assert (EP.REUSED, EP.X71_TAG, EP.X71_CHUNK) == (("c0s3501", "k0"), "c0", "read/ledger/c0__k0.json")
    rule = U.rule()
    assert (rule["G"], rule["G0"], rule["CELLS"]) == (EP.G, EP.G0, EP.CELLS)
    # the REAL banked chunk is C0 s3501's k0 at the registered sha256 and count (no stand-in)
    real = json.loads((RECORD / EP.X71_CHUNK).read_text())
    c0 = K.load_opponents()["control_finals"][0]
    assert (real["sha256"], real["target_sha256"], real["games_per_team"], real["seed"]) == (
        c0["sha256"], c0["sha256"], 1600, EP.READ_SEED) and c0["run"] == "rb_x35_c0_s3501"


# ------------------------------------------------------------------------------------------------------ the plan
def test_the_plan_is_six_targets_two_cells_each_with_x71s_cell_reused_by_hash(ready):
    p = EP.plan(models_dir=ready.models, record=ready.record)
    assert (p["schema"], p["rehearsal"], p["play_commit"], p["seed"], p["regime"]) == (
        "a3p_eprime_plan_v1", False, EP.PLAY_COMMIT, 20261020, "greedy-vs-greedy")
    assert list(p["units"]) == list(U.TAGS) and p["team_paths"] == XP.banked()["team_paths"]
    sums = dict(ln.split()[::-1] for ln in (ready.record / "SHA256SUMS").read_text().splitlines())
    for t, u in p["units"].items():
        f = ready.finals[t]
        rz = ready.models / U.responder_run(t) / "final_model.zip"
        assert (u["target"], u["target_sha256"], u["target_step"], u["target_run"]) == (f.path, f.sha256, f.step, f.run)
        assert u["cells"]["k0"] == {"path": f.path, "sha256": f.sha256, "games_per_team": 1600, "reuses": (
            {"record": XP.X71_RECORD, "chunk": EP.X71_CHUNK, "sha256": sums[EP.X71_CHUNK]} if t == "c0s3501" else None)}
        assert u["cells"]["r"] == {"path": str(rz), "sha256": sha256_file(rz), "games_per_team": 800, "reuses": None}
    assert EP.played(p) == PLAYED and len(PLAYED) == 11
    games = sum(5 * p["units"][t]["cells"][c]["games_per_team"] for t, c in ALL)
    assert games == 64_000 + 8_000 and sum(5 * p["units"][t]["cells"][c]["games_per_team"] for t, c in PLAYED) == 64_000
    w = EP.want(p, "a3ps3502", "r")
    assert (w["schema"], w["target_tag"], w["cell"], w["games_per_team"], w["play_commit"]) == (
        "a3p_eprime_chunk_v1", "a3ps3502", "r", 800, EP.PLAY_COMMIT)
    assert w["target"] == ready.finals["a3ps3502"].path and w["path"].endswith("rb_x35_a3pr_a3ps3502_s7113/final_model.zip")


@pytest.mark.parametrize("edit, why", [
    ({"step": 305_000_000}, r"\(not \+5,000,000\)"),
    ({"target_file": "/other/final_model.zip"}, r"recorded target '/other/final_model.zip' is not"),
    ({"fork_step": 300_000_170}, r"forked at 300000170, not at the target's step"),
    ({"archetype": "stall"}, r"trainee teams are 'stall'"),
    ({"ent": 0.0}, r"recorded ent_coef 0.0, not the typed 0.05"),
    ({"magnet": 0.05}, r"recorded magnet_kl_coef 0.05, not 0"),
    ({"cli_seed": 7111}, r"recorded seed 7111, not 7113"),
    ({"pins": [K.PIN, "f4b25238def57900c0305bb2a3a5a8f9edaef285"]}, r"trained at pin\(s\) .*, not 9e97cad5709d alone"),
    ({"parent": "f" * 64}, r"forked from a file with sha256 ffffffffffff, not the target's"),
    ({"parent": None}, r"its record names no fork parent sha256"),
    ({"fork_lr": 1.005e-04}, r"recorded --fork-lr 0.0001005 / --fork-lr-freeze True, not the frozen rate 5.6e-05"),
    ({"freeze": False}, r"--fork-lr-freeze False, not the frozen rate"),
    ({"teams": ["data/teams/sample/other.txt"]}, r"are not the files X71's cells were played on"),
    ({"final": False}, r"no final_model.zip \(a responder is read FINISHED only\)")])
def test_each_responder_guard_refuses_alone(ready, edit, why):
    responder(ready.models, "a3ps3502", ready.finals["a3ps3502"], **edit)
    with pytest.raises(EP.EPrimeRefused, match=why) as exc:
        EP.plan(models_dir=ready.models, record=ready.record)
    assert exc.value.code == EP.EXIT_REFUSED and "rb_x35_a3pr_a3ps3502_s7113" in str(exc.value)
    assert str(exc.value).count("rb_x35_a3pr_") == 1                  # its five siblings are not named
    responder(ready.models, "a3ps3502", ready.finals["a3ps3502"])
    assert EP.plan(models_dir=ready.models, record=ready.record)["units"]["a3ps3502"]["cells"]["r"]["reuses"] is None


def test_one_refusal_names_every_missing_or_void_file(ready, monkeypatch):
    shutil.rmtree(ready.models / "rb_x35_a3pr_c0s3503_s7113")
    make_fork(ready.models, 3501, ready.doc, ent_coef=0.0)
    (ready.models / "rb_x35_a3pr_a3ps3503_s7113" / "exploiter_record.json").unlink()
    with pytest.raises(EP.EPrimeRefused) as exc:
        EP.plan(models_dir=ready.models, record=ready.record)
    msg = str(exc.value)
    assert "rb_x35_a3pr_c0s3503_s7113: no such run under" in msg and "rb_x35_a3p_s3501: recorded ent_coef 0.0" in msg
    assert "rb_x35_a3pr_a3ps3503_s7113: rb_x35_a3pr_a3ps3503_s7113: no record" in msg
    monkeypatch.setattr(U, "registered", lambda: (_ for _ in ()).throw(U.UnitsError("A3′ is not registered")))
    with pytest.raises(EP.EPrimeRefused, match="A3′ is not registered"):
        EP.plan(models_dir=ready.models, record=ready.record)


def test_x71s_banked_cell_is_reused_only_as_c0_s3501s_k0_at_the_registered_commit(ready, tmp_path, monkeypatch):
    # the REAL record's chunk names the real C0 s3501, which the stand-in archive's file is not
    with pytest.raises(EP.EPrimeRefused, match=r"is not C0 s3501's k0 cell: \{'sha256': '09a6a2df"):
        EP.plan(models_dir=ready.models)
    rec = tmp_path / "rec"
    shutil.copytree(ready.record, rec)
    f = rec / EP.X71_CHUNK
    chunk = json.loads(f.read_text())
    f.write_text(json.dumps(dict(chunk, transport="rust_eval ")))     # any byte: the record no longer verifies
    with pytest.raises(EP.EPrimeRefused, match="no longer matches X71's SHA256SUMS"):
        EP.plan(models_dir=ready.models, record=rec)
    monkeypatch.setattr(EP, "PLAY_COMMIT", "0" * 40)
    with pytest.raises(EP.EPrimeRefused, match="X71's record names the play commit 62c4fe05.*not §15.4's 0000"):
        EP.plan(models_dir=ready.models, record=ready.record)


def test_the_lanes_split_the_played_cells_by_games_and_agree_without_talking(ready):
    p = EP.plan(models_dir=ready.models, record=ready.record)
    for n in (1, 2, 3, 4):
        lanes = EP.lane_cells(p, n)
        assert sorted(tc for lane in lanes for tc in lane) == sorted(PLAYED) and lanes == EP.lane_cells(p, n)
    load = [sum(5 * p["units"][t]["cells"][c]["games_per_team"] for t, c in lane) for lane in EP.lane_cells(p, 3)]
    assert load == [24_000, 20_000, 20_000]
    assert EP.lane_cells(p, 3)[0][:2] == [("a3ps3501", "k0"), ("a3ps3503", "k0")]
    assert EP.parse_lane(None) is None and EP.parse_lane("2/3") == (2, 3)
    for bad in ("0/3", "4/3", "1/5", "x", "1/2/3"):
        with pytest.raises(EP.EPrimeRefused) as exc:
            EP.parse_lane(bad)
        assert exc.value.code == EP.EXIT_USAGE


# ---------------------------------------------------------------------------------------------------- the driver
def test_drive_plays_the_eleven_new_cells_in_rule_5bs_shape_and_writes_the_read_once(venue):
    run = Runner()
    assert venue.drive(run) == 0
    assert [k for k, _a, _k in run.played] == PLAYED
    for (t, cell), argv, kw in run.played:
        out = venue.work / "ledger" / f"{t}__{cell}.json"
        assert argv == ["nice", "-n", "19", "taskset", "-c", "5-7", str(repo_path("scripts", "ops", "mem_cap.sh")),
                        "--name", f"a3p_eprime_{t}__{cell}", "--max-run-s", "7200", "8", "PY", "-P",
                        str(repo_path("src", "main", "x72", "probe_play.py")), "--want",
                        str(venue.work / "ledger" / f"want_{t}__{cell}.json"), "--out", str(out), "--checkout",
                        str(venue.play)]
        assert "timeout" not in argv and kw["cwd"] == str(venue.play)
        env = kw["env"]
        assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"]) == (
            str(venue.play / "src"), "", "1") and "GEN3AI_TEST_ALLOW_GPU" not in env
    doc = json.loads((venue.work / EP.READ).read_text())
    rule = U.rule()
    assert doc["schema"] == "a3p_eprime_v1" and doc["prereg"] == U.PREREG and doc["rule"] == U.RULE_FILE
    assert sorted(doc["units"]) == ["a3p", "c0"] and sorted(doc["units"]["a3p"]) == ["3501", "3502", "3503"]
    assert doc["units"]["a3p"]["3502"] == {"k0": [4180, 8000, 8000], "r": [2180, 4000, 4000]}
    assert doc["units"]["c0"]["3502"] == {"k0": [4180, 8000, 8000], "r": [2320, 4000, 4000]}
    # C0 s3501's k0 is X71's banked cell, count for count, and the read names the chunk it came from
    x71 = XP.banked(venue.record)
    assert doc["units"]["c0"]["3501"]["k0"] == [x71["cells"]["c0"]["k0"][k] for k in ("wins", "finished", "attempted")]
    assert doc["banked"] == {"record": XP.X71_RECORD, "chunk": EP.X71_CHUNK, "sha256": x71["chunks"][EP.X71_CHUNK]}
    assert not (venue.work / "ledger" / "c0s3501__k0.json").exists()
    assert doc["unit_problems"] == [] and doc["stat"] == json.loads(json.dumps(rule["e_prime"](doc["units"])))
    assert doc["lr_moved"] == [] and doc["lr_unknown"] == ["3501", "3502", "3503"]   # the stand-ins state no rate
    assert doc["stat"]["closes"] and doc["x71_c0"] == json.loads(json.dumps(rule["x71_c0"]()))
    assert rule["decide"]({"units": doc["units"], "gf_h_pp": None})["outcome"] == "INCONCLUSIVE"   # no class alone
    assert "cls" not in doc and "outcome" not in doc and doc["decides"].startswith("nothing by itself")
    log = (venue.work / "run.log").read_text()
    assert "E′ = " in log and f"decide {venue.work / EP.READ} <gf.json>" in log
    # a second drive plays nothing, writes nothing, and answers with the banked read's code
    before = (venue.work / EP.READ).read_bytes()
    again = Runner(rates={("a3ps3501", "r"): 0.9})
    assert venue.drive(again) == 0 and again.played == [] and (venue.work / EP.READ).read_bytes() == before
    assert "DONE before" in (venue.work / "run.log").read_text()


def test_the_read_reports_each_forks_dose_and_lists_the_lr_moved_ones(venue, monkeypatch, tmp_path, capsys):
    from main import dose

    lrs = {"rb_x35_a3p_s3501": 1.0047e-04, "rb_x35_a3p_s3502": 1.1056e-04, "rb_x35_a3p_s3503": None}
    asked = []

    def read_run(run_dir, upto=None):
        asked.append(Path(run_dir).name)
        lr = lrs[Path(run_dir).name]
        return {"lr_median": lr, "n_epochs": 10, "effective_batch": 65536, "source": "sidecars",
                "error": None if lr else "no lr/shape rows recorded"}

    monkeypatch.setattr(dose, "read_run", read_run)
    assert venue.drive(Runner()) == 0
    doc = json.loads((venue.work / EP.READ).read_text())
    assert asked == ["rb_x35_a3p_s3501", "rb_x35_a3p_s3502", "rb_x35_a3p_s3503"]          # the forks only, never C0
    d = doc["fork_dose"]
    assert (d["3501"]["lr_moved"], d["3502"]["lr_moved"], d["3503"]["lr_moved"]) == (False, True, None)
    assert d["3502"]["ratio_to_c0"] == pytest.approx(1.1056 / 1.005) and d["3501"]["run"] == "rb_x35_a3p_s3501"
    assert doc["lr_moved"] == ["3502"] and (EP.C0_LR_MEDIAN, EP.LR_MOVED_BAR) == (1.005e-04, 0.10)
    log = (venue.work / "run.log").read_text()
    assert "a3p s3502: LR-MOVED (lr_median 0.0001106, 1.100 x C0's)" in log
    assert "a3p s3503: no lr_median on record (no lr/shape rows recorded): rule LR-MOVED by hand" in log
    # below C0's rate counts as well; the label reaches the verdict through the read's own file
    lrs["rb_x35_a3p_s3502"] = 0.9e-04
    assert EP.fork_dose(doc["plan"])["3502"]["lr_moved"] is True
    lrs["rb_x35_a3p_s3502"] = 0.92e-04
    assert EP.fork_dose(doc["plan"])["3502"]["lr_moved"] is False
    g = tmp_path / "gf.json"
    g.write_text(json.dumps({"h_pp": [[50.5] * 8, [50.0] * 8, [51.0] * 8]}))
    capsys.readouterr()
    assert doc["lr_unknown"] == ["3503"]
    assert D.main([str(venue.work / EP.READ), str(g)]) == 2   # s3503 is not ruled
    assert "no lr_median on record for a3p s3503" in capsys.readouterr().err
    assert D.main([str(venue.work / EP.READ), str(g), "--lr-not-moved", "3503"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["labels"] == ["LR-MOVED (a3p s3502)"] and v["outcome"] == "ROBUSTNESS-GAIN"
    text = " ".join((DIR / "PREREG.md").read_text().split())
    assert ("a fork whose `lr_median` (`python -m main.dose`) differs from C0's 1.005e-04 by more than 10 % is "
            "**labelled `LR-MOVED`, not VOID**") in text


def test_the_two_drivers_files_are_one_read_only_when_g_f_played_the_forks_e_prime_read(venue, capsys):
    """E′'s driver and G-F's reader in ONE archive, then the rule's verb on their two files."""
    from main.a3p import gf as G
    from main.a3p.gf_test import play
    from main.x72 import cross as XC

    assert venue.drive(Runner()) == 0

    def gf_read(name):
        work = venue.tmp / name
        cells, shas = G.plan(models_dir=venue.models)
        XC.write_plan(work, cells, shas)
        play(venue.tmp / f"ledger_{name}", shas)
        G.read(work, venue.tmp / f"ledger_{name}")
        return str(work / "gf.json")

    argv = [str(venue.work / EP.READ)]
    ruled = [x for s in ("3501", "3502", "3503") for x in ("--lr-not-moved", s)]      # the stand-ins state no rate
    main = D.main
    first = gf_read("gf1")
    capsys.readouterr()
    assert main([*argv, first, *ruled]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ROBUSTNESS-GAIN"
    assert main([*argv, first]) == 2                                  # three doses nobody ruled
    (venue.models / "rb_x35_a3p_s3502" / "final_model.zip").write_bytes(b"re-run after a VOID")
    capsys.readouterr()
    assert main([*argv, gf_read("gf2"), *ruled]) == 2
    assert "G-F's rows are not the three A3′ finals the E′ read played" in capsys.readouterr().err


def test_a_cell_with_too_many_unfinished_games_is_written_and_the_rule_calls_it_inconclusive(venue):
    assert venue.drive(Runner(lost={("c0s3502", "r"): 201})) == EP.EXIT_INCONCLUSIVE
    doc = json.loads((venue.work / EP.READ).read_text())
    assert doc["stat"] is None and doc["unit_problems"] == ["units.c0.3502.r: 1005 of 4000 games unfinished (> 25%)"]
    assert U.rule()["decide"]({"units": doc["units"], "gf_h_pp": None})["outcome"] == "INCONCLUSIVE"
    assert venue.drive(Runner()) == EP.EXIT_INCONCLUSIVE              # the read is written ONCE


def test_two_lanes_play_their_shares_and_the_reading_driver_plays_nothing(venue):
    p = EP.plan(models_dir=venue.models, record=venue.record)
    one, two = Runner(), Runner()
    assert venue.drive(one, lane=(1, 2)) == 0 and not (venue.work / EP.READ).exists()
    assert [k for k, _a, _k in one.played] == EP.lane_cells(p, 2)[0]
    assert venue.drive(Runner(), lane=(1, 3)) == EP.EXIT_HOLD         # one split of the cells a work dir
    assert venue.drive(two, lane=(2, 2)) == 0 and not (venue.work / EP.READ).exists()
    assert sorted(k for r in (one, two) for k, _a, _k in r.played) == sorted(PLAYED)
    reader = Runner()
    assert venue.drive(reader) == 0 and reader.played == [] and (venue.work / EP.READ).is_file()
    assert "lane 1/2: its share is banked" in (venue.work / "run.log").read_text()


def test_the_read_waits_for_every_lane_and_no_lane_starts_under_a_reading_driver(venue):
    venue.work.mkdir()
    with open(venue.work / "lock", "a") as lane:                      # a lane still playing holds it shared
        fcntl.flock(lane, fcntl.LOCK_SH | fcntl.LOCK_NB)
        run = Runner()
        assert venue.drive(run) == EP.EXIT_HOLD and run.played == []
        assert venue.drive(Runner(), lane=(1, 2)) == 0                # other lanes share it
    with open(venue.work / "lock", "a") as reader:
        fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = Runner()
        assert venue.drive(run, lane=(2, 2)) == EP.EXIT_HOLD and run.played == []
    with open(venue.work / "lock.lane2of2", "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert venue.drive(Runner(), lane=(2, 2)) == EP.EXIT_HOLD
    assert venue.drive(Runner()) == 0


@pytest.mark.parametrize("runner, code", [
    (Runner(rc={("a3ps3502", "k0"): EP.PLAYER_REFUSED_RC}), EP.EXIT_REFUSED),
    (Runner(rc={("a3ps3502", "k0"): EP.MEM_CAP_BOUND_RC}), EP.EXIT_BOUND),
    (Runner(rc={("a3ps3502", "k0"): 1}), EP.EXIT_CHUNK), (Runner(write=False), EP.EXIT_BOUND)])
def test_a_cell_that_fails_refuses_or_banks_nothing_stops_the_read(venue, runner, code):
    assert venue.drive(runner) == code and not (venue.work / EP.READ).exists()
    banked = [k for k, _a, _k in runner.played][:-1] if runner.write else []
    resumed = Runner()
    assert venue.drive(resumed) == 0 and [k for k, _a, _k in resumed.played] == [k for k in PLAYED if k not in banked]
    assert len(banked) == (3 if runner.write else 0)


def test_drive_holds_at_any_commit_but_x71s_on_a_dirty_checkout_and_on_a_work_dir_inside_a_tree(venue):
    for run in (Runner(head="0" * 40), Runner(dirty=" M src/agents/x.py\n")):
        assert venue.drive(run) == EP.EXIT_HOLD and run.played == []
    assert "plays every cell at X71's play commit" in (venue.work / "run.log").read_text()
    for inside in (repo_path("a3p_eprime_work_never_made"), venue.play / "w", venue.models / "w"):
        assert EP.drive(venue.play, inside, models_dir=venue.models, record=venue.record, run=Runner()) == EP.EXIT_HOLD
        assert not inside.exists()
    assert EP.drive(venue.play, venue.tmp / "w2", models_dir=venue.tmp / "nowhere", run=Runner()) == EP.EXIT_REFUSED
    # a file that moved after the plan was written: another plan, a HOLD
    assert venue.drive(Runner(rc={("a3ps3501", "k0"): 1})) == EP.EXIT_CHUNK
    responder(venue.models, "c0s3503", venue.finals["c0s3503"])
    (venue.models / "rb_x35_a3pr_c0s3503_s7113" / "final_model.zip").write_bytes(b"retrained")
    assert venue.drive(Runner()) == EP.EXIT_HOLD and "is another plan" in (venue.work / "run.log").read_text()


def test_a_chunk_of_another_read_transport_or_count_is_refused_never_replayed_over(venue):
    assert venue.drive(Runner(rc={("c0s3503", "r"): 1})) == EP.EXIT_CHUNK
    f = venue.work / "ledger" / "a3ps3501__r.json"
    good = f.read_text()
    f.write_text(json.dumps(dict(json.loads(good), seed=1)))
    run = Runner()
    assert venue.drive(run) == EP.EXIT_REFUSED and run.played == []
    assert "banked for another read" in (venue.work / "run.log").read_text()
    chunk = json.loads(good)
    chunk["counts"] = {k: dict(c, attempted=c["attempted"] - 1, finished=c["finished"] - 1) for k, c in chunk["counts"].items()}
    f.write_text(json.dumps(chunk))
    assert venue.drive(Runner()) == EP.EXIT_REFUSED and "3995 games attempted, planned 4000" in (
        venue.work / "run.log").read_text()
    f.write_text(json.dumps(dict(json.loads(good), transport="showdown")))
    assert venue.drive(Runner()) == EP.EXIT_REFUSED and "played on 'showdown', X71's banked cells on 'rust_eval'" in (
        venue.work / "run.log").read_text()
    f.write_text(good)
    assert venue.drive(Runner()) == 0


def test_a_rehearsal_plays_every_cell_small_and_never_yields_a_read(venue):
    run = Runner()
    assert venue.drive(run, rehearsal_games=2) == 0
    assert [k for k, _a, _k in run.played] == ALL                     # X71's banked cell is NOT reused in a rehearsal
    assert all(a[a.index("--max-run-s") + 1] == "1800" and "--max-s" not in a for _k, a, _kw in run.played)
    capped = Runner()
    assert venue.drive(capped, work="capped", rehearsal_games=2, only=["c0s3502"], k0_only=True, max_s=900) == 0
    assert capped.played[0][1][capped.played[0][1].index("--max-run-s") + 1] == "900"
    files = {p.name for p in venue.work.iterdir()}
    assert {"rehearsal_plan.json", "rehearsal_ledger", "rehearsal.json"} <= files and EP.READ not in files
    reh = json.loads((venue.work / "rehearsal.json").read_text())
    assert reh["cells"]["c0s3501"]["k0"]["attempted"] == 20 and reh["cells"]["a3ps3501"]["r"]["attempted"] == 10
    assert "stat" not in reh and "units" not in reh
    with pytest.raises(EP.EPrimeRefused, match="a rehearsal has no read"):
        EP.read_doc(json.loads((venue.work / "rehearsal_plan.json").read_text()), venue.work / "rehearsal_ledger")
    # the registered read in the same work dir collects none of the rehearsal's cells
    real = Runner()
    assert venue.drive(real) == 0 and [k for k, _a, _k in real.played] == PLAYED
    for kw in ({"rehearsal_games": 0}, {"rehearsal_games": 800}, {"only": ["a3ps3501"]}, {"k0_only": True}):
        with pytest.raises(EP.EPrimeRefused) as exc:
            EP.plan(models_dir=venue.models, record=venue.record, **kw)
        assert exc.value.code == EP.EXIT_USAGE


def test_the_load_step_is_a_rehearsal_of_one_targets_k0_and_needs_no_responder(venue):
    for t in U.TAGS:
        shutil.rmtree(venue.models / U.responder_run(t))
    shutil.rmtree(venue.models / "rb_x35_a3p_s3503")                  # a fork that has not ended yet
    run = Runner()
    assert venue.drive(run, work="load", rehearsal_games=1, only=["a3ps3501"], k0_only=True) == 0
    assert [k for k, _a, _k in run.played] == [("a3ps3501", "k0")]
    w = json.loads((venue.tmp / "load" / "rehearsal_ledger" / "want_a3ps3501__k0.json").read_text())
    assert (w["path"], w["target"], w["games_per_team"], w["schema"]) == (
        venue.finals["a3ps3501"].path, venue.finals["a3ps3501"].path, 2, "a3p_eprime_rehearsal_chunk_v1")
    with pytest.raises(EP.EPrimeRefused, match="--target 'nope' is not one of"):
        EP.plan(models_dir=venue.models, rehearsal_games=1, only=["nope"])


def test_the_cli_plans_and_reports_refusals(ready, capsys, monkeypatch):
    args = ["--models-dir", str(ready.models), "--x71-record", str(ready.record)]
    assert EP.main(["plan", *args]) == 0
    assert json.loads(capsys.readouterr().out)["units"]["c0s3501"]["cells"]["k0"]["reuses"]["chunk"] == EP.X71_CHUNK
    shutil.rmtree(ready.models / "rb_x35_a3pr_c0s3501_s7113")
    assert EP.main(["plan", *args]) == EP.EXIT_REFUSED and "no such run under" in capsys.readouterr().err
    assert EP.main(["drive", *args, "--play-dir", str(ready.tmp / "p"), "--work-dir", str(ready.tmp / "w"),
                    "--lane", "3/2"]) == EP.EXIT_USAGE
