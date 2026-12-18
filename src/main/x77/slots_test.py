"""X77's slots step (``main.x77.slots``: ``main.x76.slots``' code under X77's parameter set, PREREG §8.2): every
restated value against X77's PREREG, the registered ``read_spec_kakuna.json`` and the frozen ``x77_rule.py`` (RUN,
never imported by a tool); the STOP record against the rule's own ``next_action`` and CLI; the fill (copy, hash, the
staged slots file) and every mismatch it refuses; the marker against a scratch git repository and against the read's
own settled rule; and that the module name binds the registration (X76's default never sees X77's files). X76's own
suite is ``main/x76/slots_test.py``, unedited. Synthetic finals, a synthetic archive and a scratch repository in tmp
dirs only: nothing touches ``models/``, the real archive or the registration dir.

X77's synthetic finals are X77 round runs as the launcher leaves them one registration after X76's: round 0 is X76's
round-8 ARCHIVE COPIES, round 1 a FORK of that final into ``rb_x77_swapdose_s739N``, rounds 2..8 RESTART that run,
every launch ``trunk_precision`` fp32 (:func:`make_x77_run`, on ``main/x76/finals_test.py``'s world)."""
from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from main.reads import models as RM
from main.reads.spec import ModelRef
from main.x72 import finals as F
from main.x76 import slots as M
from main.x76 import spec as S76
from main.x76.finals_test import OVER
from main.x76.finals_test import train_round as train_x76_round
from main.x76.finals_test import world as x76_world  # noqa: F401  (a fixture, under another name: X76's world)
from main.x76.finals_test import x74_world  # noqa: F401  (the fixture X76's world stands on)
from main.x77 import slots as CLI
from main.x77 import spec as S
from utils.hashing import sha256_file
from utils.paths import repo_path

LABELS = ("prev_s7391", "prev_s7392", "prev_s7393", "end_s7391", "end_s7392", "end_s7393")
REG = "designs/research_state/measurements/x77_swap_dose_2026-12-18"
DIR = repo_path(REG)
GIT = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
#: X76's round-8 stand-ins' step: what X77's round 1 forks at
X76_R8_STEP = 620_000_170 + OVER


def SP():  # noqa: N802  (X77's parameter set, built at each call as the tools build it)
    return S.x77_spec()


def make_x77_run(models: Path, seed: int, k: int) -> Path:
    """Lineage ``seed``'s run dir as the trainer leaves it after X77's round ``k``. Round 1 is a FORK of X76's
    round-8 final (``--model`` the X76 run's final, ``--seed`` and ``--run-name`` typed); rounds 2..8 RESTART the
    same run from its own ``final_model.zip`` (no ``--run-name`` typed, the lineage block unchanged). Every launch
    types ``--trunk-precision fp32``."""
    run = S.RUN_FMT.format(seed=seed)
    prun, psha = S.PARENTS[seed]
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x77 final {seed} r{k}".encode())
    (d / "final_model.magnet.pt").write_bytes(f"x77 magnet {seed} r{k}".encode())
    step = F.target(k, spec=SP()) + OVER
    fork_model = str(models / prun / "final_model.zip")
    cli = {"ent_coef": 0.0, "seed": seed, "run_name": run if k == 1 else None,
           "model": fork_model if k == 1 else str(d / "final_model.zip"),
           "steps": F.target(k, spec=SP()), "trunk_precision": "fp32"}
    md = {"num_timesteps": step,
          "pin_history": [{"git_hash": F.TRAIN_PIN, "pin_source": "pin_commit", "first_step": X76_R8_STEP,
                           "last_step": step}],
          "ent_coef": 0.0, "cli_args": cli,
          "lineage": {"schema": 1, "role": "fork", "fork_step": X76_R8_STEP,
                      "fork_parent": {"run_name": prun, "path": fork_model, "num_timesteps": X76_R8_STEP,
                                      "sha256": psha, "git_hash": F.TRAIN_PIN}}}
    (d / "metadata.json").write_text(json.dumps(md))
    (d / "model_config.json").write_text(json.dumps({"magnet_kl_coef": 0.05, "magnet_refresh_steps": 2_000_000,
                                                     "trunk_precision": "fp32"}))
    return d


def train_round(models: Path, k: int) -> None:
    for s in S.SEEDS:
        make_x77_run(models, s, k)


@pytest.fixture()
def world(x76_world, tmp_path, monkeypatch):  # noqa: F811
    """``(models, X77's archive root)``: X76's world, X76's three lineages at their round 8 ARCHIVED by X76's own
    step, and X77's registered parents (``S.PARENTS``) patched to those copies' sha256."""
    models, _x76_root = x76_world
    train_x76_round(models, 8)
    r8 = F.archive(8, models_dir=models, spec=S76.x76_spec())
    assert [f.step for f in r8] == [X76_R8_STEP] * 3
    monkeypatch.setattr(S, "PARENTS", {seed: (S.PARENTS[seed][0], f.sha256) for seed, f in zip(S.SEEDS, r8)})
    return models, tmp_path / "archive" / "x77_swap_dose" / "finals"


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x77_rule.py"))


def stop_doc(rule, k: int, outcome=None, floor: bool = False):
    """The chain's record of round ``k`` exactly as the frozen rule's CLI prints it (``decide-round`` after a look,
    ``floor-stop`` when the floor fired, ``after-round`` otherwise)."""
    nxt = rule["next_action"](k, outcome, floor)
    if outcome is not None:
        return {"round": k, "target_step": rule["target"](k), "look": True, "outcome": outcome, "next": nxt}
    return {"round": k, "target_step": rule["target"](k), "look": False, "floor_fired": floor, "next": nxt}


@pytest.fixture()
def sw(world, tmp_path, rule):
    """X77's rounds 3..8 archived by its own step; ``decision(k, outcome, floor)`` writes a stop record."""
    models, root = world
    for k in range(3, 9):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=SP())

    def decision(k=4, outcome="FLAT", floor=False, **edit):
        doc = stop_doc(rule, k, outcome, floor)
        doc["next"].update(edit)
        f = tmp_path / (f"floor_stop_r{k}.json" if floor else f"decide_r{k}.json")     # the chain's journal names
        f.write_text(json.dumps(doc, indent=1))
        return f

    said = []
    return SimpleNamespace(models=models, root=root, slots=tmp_path / "archive" / "x77_swap_dose" / "kakuna_slots",
                           decision=decision, tmp=tmp_path, said=said, say=said.append)


def tree(d: Path):
    """Every file under ``d`` with its sha256 and mtime: what "nothing was written" means."""
    return {str(p.relative_to(d)): (sha256_file(p), p.stat().st_mtime_ns) for p in sorted(d.rglob("*")) if p.is_file()}


def fill(sw, **kw):
    kw.setdefault("decision", sw.decision())
    return M.fill(kw.pop("decision"), archive_root=sw.root, root=kw.pop("root", sw.slots), say=sw.say, spec=SP(), **kw)


# ------------------------------------------------------------------------------------- the restated registration
def test_the_restated_values_are_the_frozen_rules_and_the_registered_specs(rule, monkeypatch):
    assert M.slot_labels(SP()) == LABELS == rule["SLOT_LABELS"]
    for k in range(4, 9):
        for lab in LABELS:
            assert k + M.SLOT_OFFSET[lab.split("_")[0]] == rule["slot_round"](lab, k)
    assert M.MIN_READ_ROUND == rule["MIN_READ_ROUND"] == 4 and S.MAX_ROUNDS == SP().max_rounds == rule["MAX_ROUNDS"] == 8
    assert S.CROSS_BACK == SP().cross_back == rule["LOOK_ROUNDS"] == 2 and S.SEEDS == rule["SEEDS"] and M.STOP == rule["STOP"] and M.ENT_FLOOR == rule["ENT_FLOOR"]
    assert M.LABEL_OF_OUTCOME == {rule["LOSS"]: rule["DOSE_HARM"], rule["FLAT"]: rule["PLATEAU"],
                                  rule["GAIN"]: rule["CAP"]}
    assert M.reg_dir(SP()) == REG and repo_path(M.reg_dir(SP())) == DIR and M.slots_name(8) == "slots_K8.json"
    # the registered spec: the six slot refs are THIS tool's dirs, marker file and marker line
    spec_file = DIR / "read_spec_kakuna.json"
    assert sha256_file(spec_file) == rule["SPEC_SHA256"]
    spec = json.loads(spec_file.read_text())
    archive = Path(spec["models"]["prev_s7391"]["ref"]["run"]).parents[2]       # the box's gen3ai archive, as registered
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(archive))
    root = M.slots_root(spec=SP())
    assert root == archive / "x77_swap_dose" / "kakuna_slots" and archive.name == "gen3ai_archive"
    assert root.parent == SP().archive_root().parent                     # beside the finals archive
    assert sorted(k for k, m in spec["models"].items() if m["ref"]["kind"] == "final") == sorted(LABELS)
    for lab in LABELS:
        m = spec["models"][lab]
        slot, seed = lab.split("_s")
        assert (m["arm"], m["seed"]) == ({"prev": "hi1", "end": "hi2"}[slot], int(seed))
        assert m["ref"]["min_step"] == {"prev": 680_000_170, "end": 700_000_170}[slot] == rule["target"](
            M.MIN_READ_ROUND + M.SLOT_OFFSET[slot])
        assert m["ref"] == {"kind": "final", "run": str(root / lab), "quiet_s": 300,
                            "min_step": F.target(M.MIN_READ_ROUND + M.SLOT_OFFSET[slot], spec=SP()),
                            "done_marker": [str(root / M.MARKER), M.marker_text(SP())]}
    line = M.marker_line(4, "c" * 40, spec=SP())
    assert line == "X77 KAKUNA SLOTS VERIFIED round=4 amendment=" + "c" * 40 and M.marker_text(SP()) in line


def test_the_registration_words_the_slots_step_as_the_tool_does_it():
    text = " ".join((DIR / "PREREG.md").read_text().split())
    for words in ("X76's §8.2 with X77's names. The slot refs are `final` refs on",
                  "gen3ai_archive/x77_swap_dose/kakuna_slots/prev_s739N/` and `…/end_s739N/` "
                  "(N = 1, 2, 3), `min_step` 680,000,170 (`prev`: round 3's target) and 700,000,170 (`end`: round "
                  "4's), `quiet_s` 300, and the `done_marker` line `X77 KAKUNA SLOTS VERIFIED` in "
                  "`…/kakuna_slots/SLOTS_VERIFIED`.",
                  "After the arm STOPs with a read round K ≥ 4 and BEFORE any slot game, a dated amendment (appended "
                  "to this file) records the arm label, K, and the six (archive path, sha256) of rounds K − 1 and K, "
                  "from each archive copy's `finals.json`; the same six are committed beside it as `slots_K<K>.json`: "
                  '`{"read_round": K, "slots": {"prev_s7391": "<sha256 of final_model.zip>", …, "end_s7393": "…"}}`.',
                  "Each slot then receives `final_model.zip`, `model_config.json` and `metadata.json` copied from its "
                  "archive copy and is hashed equal to it; the amendment is committed after the end line of every "
                  "chain that checks this directory; only then is the marker line written (as `X77 KAKUNA SLOTS "
                  "VERIFIED round=<K> amendment=<its commit>`). The spec is not edited.",
                  "| `hi1` | 620M + 20M × (K − 1) | X77's three finals of round K − 1 | `final` refs on three read "
                  "SLOTS `prev_s739N` (§8.2) |",
                  "| `hi2` | 620M + 20M × K | X77's three finals of the read round K | `final` refs on three read "
                  "SLOTS `end_s739N` (§8.2) |",
                  "**A read round below 4 plays no Kakuna game and no probe under this registration**",
                  "| the entropy floor fired in round k (§7) | STOP; no cross is played after it | `ENT-FLOOR` | k − 1 |",
                  "| k even, `LOSS` | STOP | `DOSE-HARM` | k − 2 |",
                  "| k even, `FLAT` | STOP | `PLATEAU-AT-REACH` | k |",
                  "| `GAIN`, k = 8 | STOP | `NOT-AT-PLATEAU-AT-CAP` | 8 |",
                  "journal `~/.claude/jobs/x35/x77/`",
                  "| **the slots step** (§8.2) | **NOT built: `main.x77.slots`.** `main.x76.slots` is X76's own code "
                  "with X76's names in it (`main.x76.spec`, the marker line, the read's spec); X77 needs it "
                  "parameterised by registration, or a second copy with its own tests."):
        assert words in text, words
    assert M.SLOT_FILES == ("final_model.zip", "model_config.json", "metadata.json")
    assert set(M.SLOT_FILES) < set(F.FILES) and M.MARKER == "SLOTS_VERIFIED" and M.SLOTS_SUBDIR == "kakuna_slots"


def test_the_tool_is_bound_to_x77_by_module_name_and_x76s_stays_x76s(sw, capsys, monkeypatch):
    """ONE code, two registrations: ``main.x77.slots`` passes X77's parameter set and takes no flag that names a
    registration; the shared module's default is still X76's, which sees none of X77's archive copies and writes
    nothing for them."""
    x, x76 = SP(), S76.x76_spec()
    assert (x.name, x.tag, x.module("slots"), x.rule_name()) == ("X77", "x77", "main.x77.slots", "x77_rule.py")
    assert x.archive_subdir == "x77_swap_dose" and x.prereg == f"{REG}/PREREG.md" and x.max_rounds == 8
    assert M.marker_text(x) == "X77 KAKUNA SLOTS VERIFIED" and M.MARKER_LINE == M.marker_text() == M.marker_text(x76)
    assert M.MARKER_LINE == "X76 KAKUNA SLOTS VERIFIED" and M.marker_line(8, "c" * 40).startswith("X76 KAKUNA ")
    assert M.slot_labels() == M.slot_labels(x76) == tuple(lab.replace("s739", "s738") for lab in LABELS)
    assert M.reg_dir() == "designs/research_state/measurements/x76_swap_dose_2026-12-12" != M.reg_dir(x)
    assert M.slots_root() == sw.tmp / "archive" / "x76_swap_dose" / "kakuna_slots" != M.slots_root(spec=x) == sw.slots
    called = []
    with monkeypatch.context() as patch:           # (never monkeypatch.undo(): it would drop the tmp archive too)
        patch.setattr(M, "main", lambda argv=None, *, spec=None: called.append((argv, spec)) or 0)
        assert CLI.main(["fill", "--decision", "x"]) == 0 and called == [(["fill", "--decision", "x"], x)]
    assert M.slots_root(spec=x) == sw.slots and x.archive_root() == sw.root      # the default roots are the tmp dir's
    for flag in ("--spec", "--registration", "--tag"):
        with pytest.raises(SystemExit):
            CLI.main(["fill", "--decision", str(sw.decision()), flag, "x76"])
    assert "python -m main.x77.slots" in capsys.readouterr().err
    # the same stop record under X76's module: X76's rounds 3 and 4 are not in this archive, and nothing is written
    d = sw.decision()
    assert M.main(["fill", "--decision", str(d)]) == 3
    err = capsys.readouterr().err
    assert "[x76 slots] REFUSED: the archive copies do not verify" in err and "rb_x76_swapdose_s7381 r3" in err
    assert CLI.main(["fill", "--decision", str(d)]) == 0 and "[x77 slots] FILLED" in capsys.readouterr().out
    assert not (sw.tmp / "archive" / "x76_swap_dose" / "kakuna_slots").exists()
    assert sorted(p.name for p in sw.slots.iterdir()) == sorted(LABELS + ("slots_K4.json", "amendment_K4.md"))
    note = (sw.slots / "amendment_K4.md").read_text()
    assert "written by `python -m main.x77.slots fill`" in note and "python -m main.x77.finals verify --round 3" in note
    assert f"`python -m main.x77.slots mark --decision {d} --amendment <this commit>`" in note and "x76" not in note
    with pytest.raises(M.SlotsError, match="the stop record is not x77_rule.py's output: no `next` block"):
        M.stop_of({"round": 4}, spec=x)
    with pytest.raises(M.SlotsError, match="the stop record is not x76_rule.py's output: no `next` block"):
        M.stop_of({"round": 4})


# ------------------------------------------------------------------------------------- the stop record
def test_the_stop_record_is_read_as_the_frozen_rule_writes_it(rule):
    got = set()
    for k in range(1, 9):
        for outcome, floor in (("GAIN", False), ("LOSS", False), ("FLAT", False), ("INCONCLUSIVE", False),
                               (None, True), (None, False)):
            try:
                doc = stop_doc(rule, k, outcome, floor)
            except ValueError:                       # the rule itself refuses a cross class after an odd round
                assert outcome is not None and k % 2 == 1
                continue
            nxt = doc["next"]
            if nxt["action"] == "STOP" and nxt["read_round"] >= 4:
                assert M.stop_of(doc, spec=SP()) == (k, nxt["arm_label"], nxt["read_round"]) and nxt["kakuna_read"] is True
                got.add((k, nxt["arm_label"], nxt["read_round"]))
            else:
                with pytest.raises(M.SlotsError):
                    M.stop_of(doc, spec=SP())
    assert got == {(4, "PLATEAU-AT-REACH", 4), (6, "PLATEAU-AT-REACH", 6), (8, "PLATEAU-AT-REACH", 8),
                   (6, "DOSE-HARM", 4), (8, "DOSE-HARM", 6), (8, "NOT-AT-PLATEAU-AT-CAP", 8),
                   (5, "ENT-FLOOR", 4), (6, "ENT-FLOOR", 5), (7, "ENT-FLOOR", 6), (8, "ENT-FLOOR", 7)}


def test_the_rules_own_cli_output_is_a_stop_record(rule, capsys, tmp_path):
    assert rule["main"](["x77_rule.py", "floor-stop", "6"]) == 0
    assert M.stop_of(json.loads(capsys.readouterr().out), spec=SP()) == (6, "ENT-FLOOR", 5)
    h = tmp_path / "h.json"
    for cell, want in ((50.0, (4, "PLATEAU-AT-REACH", 4)), (48.0, None), (52.0, None)):
        h.write_text(json.dumps({"h_pp": [[cell] * 3] * 3}))
        assert rule["main"](["x77_rule.py", "decide-round", "4", str(h)]) == 0
        doc = json.loads(capsys.readouterr().out)
        if want is not None:
            assert M.stop_of(doc, spec=SP()) == want
            continue
        with pytest.raises(M.SlotsError, match="not a STOP" if cell > 50 else "read round 2 is not one of 4..8"):
            M.stop_of(doc, spec=SP())                           # a GAIN at round 4 continues; a LOSS there reads round 2
    assert rule["main"](["x77_rule.py", "after-round", "5"]) == 0
    with pytest.raises(M.SlotsError, match="'CONTINUE', not a STOP"):
        M.stop_of(json.loads(capsys.readouterr().out), spec=SP())


@pytest.mark.parametrize("k, outcome, floor, edit, why", [
    (4, "FLAT", False, {"read_round": 5}, "not a STOP the rule writes"),
    (4, "FLAT", False, {"read_round": True}, "not a STOP the rule writes"),
    (4, "FLAT", False, {"arm_label": "NOT-AT-PLATEAU-AT-CAP"}, "not a STOP the rule writes"),
    (6, "LOSS", False, {"read_round": 6}, "not a STOP the rule writes"),
    (6, "LOSS", False, {"arm_label": "PLATEAU-AT-REACH", "read_round": 6}, "not a STOP the rule writes"),
    (6, "GAIN", False, {"action": "STOP", "arm_label": "NOT-AT-PLATEAU-AT-CAP", "read_round": 6},
     "not a STOP the rule writes"),
    (6, None, True, {"read_round": 6}, "not a STOP the rule writes"),
    (5, None, False, {"action": "STOP", "arm_label": "PLATEAU-AT-REACH", "read_round": 5},
     "not a STOP the rule writes"),
    (5, None, False, {"action": "STOP", "arm_label": "PLATEAU-AT-REACH", "read_round": 5, "_outcome": "FLAT"},
     "not a STOP the rule writes"),                       # an odd round has no cross, whatever class the file names
    (7, None, False, {"action": "STOP", "arm_label": "DOSE-HARM", "read_round": 5, "_outcome": "LOSS"},
     "not a STOP the rule writes"),
    (8, "INCONCLUSIVE", False, {}, "'HOLD', not a STOP"),
    (2, "FLAT", False, {}, "read round 2 is not one of 4..8"),
    (4, None, True, {}, "read round 3 is not one of 4..8"),
])
def test_a_record_the_rule_cannot_have_written_is_refused(rule, k, outcome, floor, edit, why):
    doc = stop_doc(rule, k, outcome, floor)
    edit = dict(edit)
    if "_outcome" in edit:
        doc["outcome"] = edit.pop("_outcome")
    doc["next"].update(edit)
    with pytest.raises(M.SlotsError, match=why):
        M.stop_of(doc, spec=SP())


def test_a_file_that_is_not_a_stop_record_is_refused(sw):
    for body, why in (("[]", "no `next` block"), ("{}", "no `next` block"), ('{"round": 9, "next": {}}', "round is 9"),
                      ('{"round": true, "next": {}}', "round is True"), ("not json", "unreadable")):
        f = sw.tmp / "bad.json"
        f.write_text(body)
        with pytest.raises(M.SlotsError, match=why):
            fill(sw, decision=f)
    with pytest.raises(M.SlotsError, match="unreadable"):
        fill(sw, decision=sw.tmp / "nowhere.json")
    # a STOP the rule writes, under a name the chain does not journal it as
    good = sw.decision(6, None, True)
    for name, why in (("decide_r6.json", "the chain journals the ENT-FLOOR stop of round 6 as floor_stop_r6.json"),
                      ("floor_stop_r5.json", "as floor_stop_r6.json"), ("x.json", "not named as the chain's record")):
        f = sw.tmp / "renamed" / name
        f.parent.mkdir(exist_ok=True)
        f.write_text(good.read_text())
        with pytest.raises(M.SlotsError, match=why):
            fill(sw, decision=f)
    f = sw.tmp / "renamed" / "floor_stop_r4.json"
    f.write_text(sw.decision(4, "FLAT").read_text())
    with pytest.raises(M.SlotsError, match="the PLATEAU-AT-REACH stop of round 4 as decide_r4.json"):
        fill(sw, decision=f)
    assert not sw.slots.exists()


# ------------------------------------------------------------------------------------- the fill
def test_fill_copies_the_six_archive_copies_hashes_them_and_stages_the_slots_file(sw, rule):
    before = tree(sw.root)
    out = fill(sw)
    assert (out["read_round"], out["arm_label"]) == (4, "PLATEAU-AT-REACH") and tree(sw.root) == before
    assert sorted(p.name for p in sw.slots.iterdir()) == sorted(LABELS + ("slots_K4.json", "amendment_K4.md"))
    record = {"models": {}}
    for lab in LABELS:
        slot, seed = lab.split("_s")
        k = 4 + M.SLOT_OFFSET[slot]
        src = sw.root / f"r{k}" / f"rb_x77_swapdose_s{seed}"
        man = json.loads((src / "finals.json").read_text())
        assert sorted(p.name for p in (sw.slots / lab).iterdir()) == sorted(M.SLOT_FILES)
        for n in M.SLOT_FILES:
            dst = sw.slots / lab / n
            assert dst.read_bytes() == (src / n).read_bytes() and sha256_file(dst) == man["files"][n]["sha256"]
            assert dst.stat().st_mtime_ns == (src / n).stat().st_mtime_ns          # the copy keeps the file's time
        step = json.loads((sw.slots / lab / "metadata.json").read_text())["num_timesteps"]
        assert rule["target"](k) <= step < rule["target"](k) + 20_000_000 and man["step"] == step
        record["models"][lab] = {"sha256": sha256_file(sw.slots / lab / "final_model.zip"), "step": step}
    text = (sw.slots / "slots_K4.json").read_text()
    doc = json.loads(text)
    assert doc == out["doc"] == {"read_round": 4, "slots": {lab: record["models"][lab]["sha256"] for lab in LABELS}}
    assert text == json.dumps(doc, indent=1) + "\n" and list(doc["slots"]) == list(LABELS)
    # the frozen rule's own check of a record that played these slot files against this slots file: no problem;
    # the same files under another read round, or one other sha256, are the rule's HOLD
    assert rule["slot_problems"](record, doc) == []
    assert len(rule["slot_problems"](record, dict(doc, read_round=5))) == 6
    assert len(rule["slot_problems"](record, {"read_round": 4, "slots": dict(doc["slots"], end_s7393="f" * 64)})) == 1
    note = (sw.slots / "amendment_K4.md").read_text()
    assert "**Arm label `PLATEAU-AT-REACH`; read round K = 4.**" in note and "[`slots_K4.json`](slots_K4.json)" in note
    assert "`X77 KAKUNA SLOTS VERIFIED round=4 amendment=<this commit>`" in note and "every one of the 18 files" in note
    for lab in LABELS:
        slot, seed = lab.split("_s")
        src = sw.root / f"r{4 + M.SLOT_OFFSET[slot]}" / f"rb_x77_swapdose_s{seed}"
        assert (f"| `{lab}` | {4 + M.SLOT_OFFSET[slot]} | `{src / 'final_model.zip'}` | "
                f"{record['models'][lab]['step']:,} | `{doc['slots'][lab]}` | `{sha256_file(src / 'finals.json')}` |"
                ) in note
    assert "FILLED: 18 slot files hash equal to their archive copies" in sw.said[-1]
    assert f"commit {sw.slots / 'slots_K4.json'} as {REG}/slots_K4.json" in sw.said[-1]
    assert (f"python -m main.x77.slots mark --decision {sw.tmp / 'decide_r4.json'} --amendment <that commit>"
            in sw.said[-1])
    # the read's own copy step takes a slot as it is: the zip with the run's model_config.json beside it
    dst, sha = RM.copy_checked(sw.slots / "end_s7391" / "final_model.zip", sw.tmp / "state_ckpts" / "end_s7391",
                               doc["slots"]["end_s7391"])
    assert sha == doc["slots"]["end_s7391"] and (dst.parent / "model_config.json").is_file()
    # again: the same bytes are left as they are
    filled = tree(sw.slots)
    assert fill(sw)["doc"] == doc and tree(sw.slots) == filled and tree(sw.root) == before
    assert sum("already holds the same bytes" in line for line in sw.said) == 6


@pytest.mark.parametrize("k, outcome, floor, label, read", [
    (6, None, True, "ENT-FLOOR", 5),               # an odd read round: prev = round 4, end = round 5
    (8, "LOSS", False, "DOSE-HARM", 6),
    (8, "GAIN", False, "NOT-AT-PLATEAU-AT-CAP", 8),
])
def test_the_slots_hold_the_finals_of_the_read_round_and_the_one_before(sw, rule, k, outcome, floor, label, read):
    out = fill(sw, decision=sw.decision(k, outcome, floor))
    assert (out["read_round"], out["arm_label"]) == (read, label)
    assert (sw.slots / f"slots_K{read}.json").is_file()
    record = {"models": {}}
    for lab in LABELS:
        rnd = rule["slot_round"](lab, read)
        f = F.load_final(rnd, int(lab.split("_s")[1]), root=sw.root, spec=SP())
        assert sha256_file(sw.slots / lab / "final_model.zip") == f.sha256 == out["doc"]["slots"][lab]
        record["models"][lab] = {"sha256": f.sha256, "step": f.step}
    assert rule["slot_problems"](record, out["doc"]) == []


def test_a_dry_run_checks_everything_and_writes_nothing(sw):
    before = tree(sw.root)
    out = fill(sw, dry_run=True)
    assert not sw.slots.exists() and tree(sw.root) == before and out["read_round"] == 4
    assert "DRY RUN: nothing was written. Would write 18 slot file(s)" in sw.said[-1]
    assert json.dumps(out["doc"], indent=1) in sw.said[-1]
    assert sum(": copy final_model.zip, model_config.json, metadata.json" in line for line in sw.said) == 6
    # a dry run REFUSES what the fill would refuse
    (sw.root / "r3" / "rb_x77_swapdose_s7392" / "model_config.json").write_text("{}")
    with pytest.raises(M.SlotsError, match="rb_x77_swapdose_s7392 r3: model_config.json .* no longer match"):
        fill(sw, dry_run=True)
    assert not sw.slots.exists()


def _other_bytes(sw, rel):
    f = sw.root / rel
    f.write_bytes(f.read_bytes() + b"x")


@pytest.mark.parametrize("damage, why", [
    (lambda sw: _other_bytes(sw, "r4/rb_x77_swapdose_s7391/final_model.zip"),
     "rb_x77_swapdose_s7391 r4: final_model.zip .* no longer match"),
    (lambda sw: _other_bytes(sw, "r3/rb_x77_swapdose_s7393/metadata.json"),
     "rb_x77_swapdose_s7393 r3: metadata.json .* no longer match"),
    (lambda sw: _other_bytes(sw, "r4/rb_x77_swapdose_s7392/final_model.magnet.pt"),
     "rb_x77_swapdose_s7392 r4: final_model.magnet.pt .* no longer match"),
    (lambda sw: (sw.root / "r3" / "rb_x77_swapdose_s7391" / "finals.json").unlink(),
     "rb_x77_swapdose_s7391 r3: no finals.json"),
    (lambda sw: shutil.rmtree(sw.root / "r4"), "r4: no finals.json(.|\n)*r4: no finals.json(.|\n)*r4: no finals.json"),
    (lambda sw: shutil.copytree(sw.root / "r5" / "rb_x77_swapdose_s7391", sw.root / "r4" / "rb_x77_swapdose_s7391",
                                dirs_exist_ok=True), "finals.json: names .*'round': 5"),
])
def test_an_archive_copy_that_does_not_verify_refuses_the_fill_before_any_write(sw, damage, why):
    damage(sw)
    with pytest.raises(M.SlotsError, match=f"the archive copies do not verify:(.|\n)*{why}"):
        fill(sw)
    assert not sw.slots.exists()


def _slot_file(sw, lab="end_s7392", name="final_model.zip", body=b"other bytes"):
    (sw.slots / lab).mkdir(parents=True, exist_ok=True)
    (sw.slots / lab / name).write_bytes(body)


@pytest.mark.parametrize("prepare, why", [
    (lambda sw: _slot_file(sw), "end_s7392/final_model.zip: sha256 .*a slot file is never overwritten"),
    (lambda sw: _slot_file(sw, "prev_s7391", "metadata.json"), "prev_s7391/metadata.json: sha256 .* never overwritten"),
    (lambda sw: _slot_file(sw, name="final_model.magnet.pt"), "end_s7392: holds final_model.magnet.pt, which no slot"),
    (lambda sw: (sw.slots.mkdir(parents=True), (sw.slots / "end_s7391").write_text("a file")),
     "end_s7391: not a directory of its own"),
    (lambda sw: (sw.slots.mkdir(parents=True), (sw.tmp / "elsewhere").mkdir(),
                 (sw.slots / "prev_s7392").symlink_to(sw.tmp / "elsewhere")),
     "prev_s7392: not a directory of its own .a symbolic link"),
    (lambda sw: ((sw.slots / "end_s7393").mkdir(parents=True), (sw.slots / "end_s7393" / "final_model.zip").symlink_to(
        sw.root / "r4" / "rb_x77_swapdose_s7393" / "final_model.zip")),
     "end_s7393/final_model.zip: a symbolic link .a slot holds its own copy"),
    (lambda sw: _slot_file(sw, "prev_s7393", ".metadata.json.tmp-4242"),
     "prev_s7393: holds .metadata.json.tmp-4242, which no slot receives .*; .metadata.json.tmp-4242 is what an "
     "interrupted copy leaves: remove it and re-run"),
    (lambda sw: (sw.slots.mkdir(parents=True), (sw.slots / "slots_K5.json").write_text("{}")),
     "slots_K5.json: a slots file of another read round"),
    (lambda sw: (sw.slots.mkdir(parents=True), (sw.slots / "slots_K4.json").write_text('{"read_round": 4}')),
     "slots_K4.json: not what the archive copies of rounds 3 and 4 hash to now"),
    (lambda sw: (sw.slots.mkdir(parents=True),
                 (sw.slots / "SLOTS_VERIFIED").write_text(M.marker_line(5, "c" * 40, spec=SP()) + "\n")),
     "already holds 'X77 KAKUNA SLOTS VERIFIED round=5 .* not read round 4's marker"),
    (lambda sw: (sw.slots.mkdir(parents=True),
                 (sw.slots / "SLOTS_VERIFIED").write_text(M.marker_line(4, "c" * 40, spec=SP()) + "\n")),
     "holds the marker line and 18 slot file.s. or slots_K4.json are missing"),
])
def test_a_slots_root_that_is_not_this_read_rounds_refuses_the_fill_and_writes_nothing(sw, prepare, why):
    prepare(sw)
    before = tree(sw.slots)
    with pytest.raises(M.SlotsError, match=why):
        fill(sw)
    assert tree(sw.slots) == before
    with pytest.raises(M.SlotsError, match=why):
        fill(sw, dry_run=True)


def test_the_slots_are_never_under_a_checkout_the_registration_dir_models_or_the_finals_archive(sw, monkeypatch):
    # THIS checkout's real paths are only JUDGED (the judge writes nothing): were the guard gone, no test would
    # fill the registration dir
    for real in (DIR / "kakuna_slots", repo_path("src") / "x", repo_path()):
        assert [p for p in M._venue_problems(real, sw.root, SP()) if f"inside a git checkout ({repo_path()})" in p]
    assert M._venue_problems(sw.slots, sw.root, SP()) == [] and M._checkout_of(sw.slots) is None
    # the refusal itself, on stand-ins in the tmp dir: a checkout (a main one's .git dir, a worktree's .git file)
    for kind in ("dir", "file"):
        fake = sw.tmp / f"checkout_{kind}"
        fake.mkdir()
        (fake / ".git").mkdir() if kind == "dir" else (fake / ".git").write_text("gitdir: elsewhere")
        for root in (fake / REG / "kakuna_slots", fake):
            with pytest.raises(M.SlotsError, match="inside a git checkout .*nothing is written under a checkout"):
                fill(sw, root=root)
        assert sorted(p.name for p in fake.iterdir()) == [".git"]
    link = sw.tmp / "link_into_checkout"
    link.symlink_to(sw.tmp / "checkout_dir")
    with pytest.raises(M.SlotsError, match="inside a git checkout"):
        fill(sw, root=link / "kakuna_slots")
    with pytest.raises(M.SlotsError, match="inside the finals archive"):
        fill(sw, root=sw.root / "kakuna_slots")
    assert not (sw.root / "kakuna_slots").exists()
    monkeypatch.setattr(M, "main_models_dir", lambda: sw.models)
    with pytest.raises(M.SlotsError, match="inside models/"):
        fill(sw, root=sw.models / "kakuna_slots")
    assert not (sw.models / "kakuna_slots").exists()


def test_the_registered_slots_root_is_filled_only_from_the_registered_finals_archive(sw):
    other = sw.tmp / "other_archive" / "finals"
    shutil.copytree(sw.root, other)
    assert M.slots_root(spec=SP()) == sw.slots and SP().archive_root() == sw.root      # the fixture's registered pair
    with pytest.raises(M.SlotsError, match="the registered slots root .* is filled only from the registered finals "
                                           "archive .*, not from .*other_archive/finals"):
        M.fill(sw.decision(), archive_root=other, say=sw.say, spec=SP())
    assert not sw.slots.exists()
    # a scratch slots root may take another archive's copies (a rehearsal), and the default pair needs no flag
    assert M.fill(sw.decision(), archive_root=other, root=sw.tmp / "scratch_slots", say=sw.say, spec=SP())["read_round"] == 4
    assert M.fill(sw.decision(), say=sw.say, spec=SP())["read_round"] == 4 and (sw.slots / "slots_K4.json").is_file()


def test_a_file_that_changes_under_the_copy_is_refused_and_leaves_no_slot_file(sw, monkeypatch):
    real = shutil.copy2

    def torn(src, dst):
        real(src, dst)
        if Path(src).name == "metadata.json" and "prev_s7392" in str(dst):
            Path(dst).write_text("torn")

    monkeypatch.setattr(M.shutil, "copy2", torn)
    with pytest.raises(M.SlotsError, match="metadata.json: sha256 .* in the copy, .* in finals.json: nothing was "
                                           "written to .*prev_s7392/metadata.json"):
        fill(sw)
    assert not (sw.slots / "prev_s7392" / "metadata.json").exists()
    assert not list(sw.slots.rglob("*.tmp-*")) and not (sw.slots / "slots_K4.json").exists()
    # the SOURCE moved under the copy (the copy itself is what finals.json records)
    src = sw.root / "r4" / "rb_x77_swapdose_s7391" / "model_config.json"
    kept = src.read_bytes()

    def moved(a, b):
        real(a, b)
        if Path(a) == src:
            src.write_bytes(kept + b" ")

    monkeypatch.setattr(M.shutil, "copy2", moved)
    with pytest.raises(M.SlotsError, match="rb_x77_swapdose_s7391/model_config.json: sha256 .*nothing was written"):
        fill(sw)
    assert not (sw.slots / "end_s7391" / "model_config.json").exists()
    src.write_bytes(kept)
    monkeypatch.setattr(M.shutil, "copy2", real)
    # a slot file that is not its archive copy's bytes once it is in place: no slots file is staged
    swap = M.os.replace

    def spoiled(a, b):
        swap(a, b)
        if str(b).endswith("end_s7393/metadata.json"):
            Path(b).write_text("spoiled")

    monkeypatch.setattr(M.os, "replace", spoiled)
    with pytest.raises(M.SlotsError, match="the slots do not hash equal to their archive copies:(.|\n)*"
                                           "end_s7393/metadata.json: sha256"):
        fill(sw)
    assert not (sw.slots / "slots_K4.json").exists() and not (sw.slots / "amendment_K4.md").exists()
    monkeypatch.setattr(M.os, "replace", swap)
    (sw.slots / "end_s7393" / "metadata.json").unlink()
    assert fill(sw)["read_round"] == 4 and (sw.slots / "slots_K4.json").is_file()     # the re-run finishes the fill


# ------------------------------------------------------------------------------------- the marker
def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *GIT, *args], check=True, capture_output=True, text=True).stdout


def amend(repo: Path, slots_file: Path, *, prereg=None, name=None, body=None) -> str:
    """Commit the amendment on the scratch repository's ``main``: the PREREG naming the six sha256, and the slots
    file beside it. Returns the commit."""
    doc = json.loads(slots_file.read_text())
    reg = repo / REG
    reg.mkdir(parents=True, exist_ok=True)
    text = "\n".join(doc["slots"].values()) if prereg is None else prereg
    (reg / "PREREG.md").write_text(f"# X77\n\n### Amendment 1: the read round is {doc['read_round']}\n\n{text}\n")
    (reg / (name or slots_file.name)).write_text(slots_file.read_text() if body is None else body)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "the amendment")
    return git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture()
def marked(sw):
    """The slots filled at K = 4 and a scratch repository on ``main`` with one earlier commit."""
    decision = sw.decision()
    fill(sw, decision=decision)
    repo = sw.tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "README").write_text("x")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")

    def mark(commit, decision=decision, **kw):
        return M.mark(decision, commit, archive_root=sw.root, root=sw.slots, repo=repo, say=sw.say, spec=SP(), **kw)

    return SimpleNamespace(sw=sw, repo=repo, mark=mark, staged=sw.slots / "slots_K4.json", decision=decision,
                           marker=sw.slots / "SLOTS_VERIFIED")


def _ref(sw, lab):
    return ModelRef(kind="final", run=str(sw.slots / lab), quiet_s=300,
                    min_step=F.target(4 + M.SLOT_OFFSET[lab.split("_")[0]], spec=SP()),
                    done_marker=(str(sw.slots / M.MARKER), M.marker_text(SP())))


def test_mark_writes_the_marker_line_once_and_only_then_do_the_slots_stop_waiting(marked, monkeypatch):
    w, sw = marked, marked.sw
    c = amend(w.repo, w.staged)

    def settled(lab):                               # the read's own settled rule on the slot, 301 s from now
        step = json.loads((sw.slots / lab / "metadata.json").read_text())["num_timesteps"]
        return RM.settled_final(_ref(sw, lab), now=time.time() + 301, step_of=lambda z: step)

    assert all(isinstance(settled(lab), RM.NotReady) for lab in LABELS)
    before = tree(sw.slots)
    line = w.mark(c, dry_run=True)
    assert line == f"X77 KAKUNA SLOTS VERIFIED round=4 amendment={c}" and len(c) == 40
    assert tree(sw.slots) == before and not w.marker.exists() and "DRY RUN: nothing was written" in sw.said[-1]
    assert isinstance(settled("end_s7391"), RM.NotReady)
    assert w.mark(c[:10]) == line and w.marker.read_text() == line + "\n"          # an abbreviation is resolved
    assert {k: v for k, v in tree(sw.slots).items() if k != "SLOTS_VERIFIED"} == before
    for lab in LABELS:
        assert settled(lab) == sw.slots / lab / "final_model.zip"
    # once: the same commit again writes nothing; another commit is refused; a fill after it writes nothing
    stamp = w.marker.stat().st_mtime_ns
    assert w.mark(c) == line and w.marker.stat().st_mtime_ns == stamp and "MARKED before" in sw.said[-1]
    (w.repo / "later").write_text("x")
    git(w.repo, "add", "-A")
    git(w.repo, "commit", "-q", "-m", "later")
    later = git(w.repo, "rev-parse", "HEAD").strip()
    with pytest.raises(M.SlotsError, match="already holds .* \\(the marker is written ONCE\\)"):
        w.mark(later)
    with monkeypatch.context() as patch:                              # a second `mark` that raced the first one
        patch.setattr(M, "_parse_marker", lambda root: None)
        with pytest.raises(M.SlotsError, match="SLOTS_VERIFIED appeared while this ran .*nothing was written over it"):
            w.mark(c)
    assert w.marker.read_text() == line + "\n"
    after = tree(sw.slots)
    assert fill(sw)["read_round"] == 4 and tree(sw.slots) == after and "FILLED and MARKED before" in sw.said[-1]
    (sw.slots / "end_s7393" / "metadata.json").unlink()
    with pytest.raises(M.SlotsError, match="holds the marker line and 1 slot file.s. or slots_K4.json are missing"):
        fill(sw)
    assert tree(sw.slots) == {k: v for k, v in after.items() if k != "end_s7393/metadata.json"}


def _on_a_branch(w):
    git(w.repo, "checkout", "-q", "-b", "side")
    c = amend(w.repo, w.staged)
    git(w.repo, "checkout", "-q", "main")
    return c


def _main_moved(w):
    c = amend(w.repo, w.staged)
    (w.repo / REG / "slots_K4.json").write_text('{"read_round": 4, "slots": {}}')
    git(w.repo, "commit", "-q", "-am", "changed after the amendment")
    return c


def _the_commit_before(w):
    before = git(w.repo, "rev-parse", "HEAD").strip()
    amend(w.repo, w.staged)                         # main carries the slots file; the named commit does not
    return before


def _a_commit_after(w):
    amend(w.repo, w.staged)
    (w.repo / "later").write_text("x")              # a descendant carries the file and the PREREG, and adds neither
    git(w.repo, "add", "-A")
    git(w.repo, "commit", "-q", "-m", "later")
    return git(w.repo, "rev-parse", "HEAD").strip()


@pytest.mark.parametrize("commit_of, why", [
    (lambda w: "0" * 40, "is not a commit of"),
    (lambda w: "--upload-pack=x", "is not a commit sha"),
    (lambda w: "main", "is not a commit sha"),
    (lambda w: git(w.repo, "rev-parse", "HEAD").strip(), "does not carry .*slots_K4.json equal .*no such file"),
    (_on_a_branch, "is not on main"),
    (_the_commit_before, "the commit [0-9a-f]{9} does not carry .*slots_K4.json equal .*no such file"),
    (_a_commit_after, "the parent of the commit [0-9a-f]{9} already carries .*slots_K4.json: .* is not the "
                      "amendment's commit .the one that adds it"),
    (lambda w: amend(w.repo, w.staged, body=w.staged.read_text().replace('"read_round": 4', '"read_round": 5')),
     "does not carry .*slots_K4.json equal to the archive copies' sha256 .it names"),
    (lambda w: amend(w.repo, w.staged, body="not json"), "no such file, or not JSON"),
    (lambda w: amend(w.repo, w.staged, name="slots_K5.json"), "does not carry .*slots_K4.json"),
    (lambda w: amend(w.repo, w.staged, prereg="\n".join(list(json.loads(w.staged.read_text())["slots"].values())[:5])),
     "PREREG.md at the commit .* does not name the sha256 of end_s7393"),
    (_main_moved, "main does not carry .*slots_K4.json equal"),
])
def test_a_commit_that_is_not_the_amendments_on_main_writes_no_marker(marked, commit_of, why):
    w = marked
    c = commit_of(w)
    before = tree(w.sw.slots)
    for dry in (True, False):
        with pytest.raises(M.SlotsError, match=f"read round 4's marker is NOT written:(.|\n)*{why}"):
            w.mark(c, dry_run=dry)
    assert tree(w.sw.slots) == before and not w.marker.exists()


def _swap(w):
    a, b = w.sw.slots / "prev_s7391", w.sw.slots / "end_s7391"
    a.rename(w.sw.slots / "x")
    b.rename(a)
    (w.sw.slots / "x").rename(b)


@pytest.mark.parametrize("damage, why", [
    (lambda w: (w.sw.slots / "end_s7391" / "final_model.zip").write_bytes(b"moved"),
     "end_s7391/final_model.zip: sha256 .* never overwritten"),
    (lambda w: (w.sw.slots / "prev_s7393" / "model_config.json").unlink(),
     "prev_s7393/model_config.json: missing .the slot is not filled"),
    (lambda w: (w.sw.slots / "prev_s7392" / "notes.txt").write_text("x"), "prev_s7392: holds notes.txt"),
    (_swap, "prev_s7391/final_model.zip: sha256 (.|\n)*end_s7391/final_model.zip: sha256"),
    (lambda w: _other_bytes(w.sw, "r4/rb_x77_swapdose_s7393/final_model.zip"), "the archive copies do not verify"),
    (lambda w: w.staged.write_text(w.staged.read_text().replace("\n", "")), "slots_K4.json: not what the archive"),
    (lambda w: (w.sw.slots / "slots_K6.json").write_text(w.staged.read_text()), "holds 2 slots file"),
    (lambda w: w.staged.rename(w.sw.slots / "slots_K5.json"), "named for another read round than the 4 it holds"),
    (lambda w: w.staged.write_text("[]"), "not a slots file"),
    (lambda w: w.staged.unlink(), "holds 0 slots file.s. .none., not exactly one: run `fill` first"),
    (lambda w: (w.sw.slots / "end_s7392" / "final_model.zip").unlink() or
     (w.sw.slots / "end_s7392" / "final_model.zip").symlink_to(
         w.sw.root / "r4" / "rb_x77_swapdose_s7392" / "final_model.zip"),
     "end_s7392/final_model.zip: a symbolic link"),
])
def test_slots_that_no_longer_hash_equal_to_their_archive_copies_write_no_marker(marked, damage, why):
    w = marked
    c = amend(w.repo, w.staged)
    damage(w)
    with pytest.raises(M.SlotsError, match=why):
        w.mark(c)
    assert not w.marker.exists()


def test_mark_takes_the_read_round_from_the_stop_record_too(marked):
    """The staged slots file and the commit are read round 4's; a stop record that reads another round, or that is
    no STOP, writes no marker."""
    w, sw = marked, marked.sw
    c = amend(w.repo, w.staged)
    for decision, why in ((sw.decision(8, "FLAT"), "slots_K4.json is read round 4's and the stop record .* names "
                                                    "read round 8"),
                          (sw.decision(6, None, True), "names read round 5"),
                          (sw.decision(4, "GAIN"), "'CONTINUE', not a STOP"),
                          (sw.tmp / "nowhere.json", "unreadable")):
        with pytest.raises(M.SlotsError, match=why):
            w.mark(c, decision=decision)
    assert not w.marker.exists()
    assert w.mark(c, decision=sw.decision(6, "LOSS")).endswith(f"round=4 amendment={c}")     # DOSE-HARM at 6 reads 4


# ------------------------------------------------------------------------------------- the CLI
def test_the_cli_fills_dry_runs_and_refuses_with_exit_3(sw, capsys):
    common = ["--archive-root", str(sw.root), "--slots-root", str(sw.slots)]
    d = str(sw.decision())
    assert CLI.main(["fill", "--decision", d, *common, "--dry-run"]) == 0 and not sw.slots.exists()
    assert "DRY RUN: nothing was written" in capsys.readouterr().out
    assert CLI.main(["fill", "--decision", d, *common]) == 0 and (sw.slots / "slots_K4.json").is_file()
    assert "[x77 slots] FILLED" in capsys.readouterr().out
    assert CLI.main(["fill", "--decision", str(sw.decision(6, "LOSS")), *common]) == 0       # DOSE-HARM at 6 reads 4
    capsys.readouterr()
    assert CLI.main(["fill", "--decision", str(sw.decision(8, "FLAT")), *common]) == 3       # another read round's
    assert "[x77 slots] REFUSED: the slots root is not read round 8's" in capsys.readouterr().err
    assert CLI.main(["fill", "--decision", str(sw.decision(4, "GAIN")), *common]) == 3
    assert "[x77 slots] REFUSED: the record of round 4 is 'CONTINUE', not a STOP" in capsys.readouterr().err
    # mark reads THIS checkout's history: a commit that does not exist there writes nothing
    d = str(sw.decision())                          # round 4's FLAT again (the GAIN above took the file's name)
    assert CLI.main(["mark", "--decision", d, "--amendment", "0" * 40, *common]) == 3
    assert "is not a commit of" in capsys.readouterr().err and not (sw.slots / "SLOTS_VERIFIED").exists()
    # a path that cannot be written is a refusal, never a traceback
    (sw.tmp / "a_file").write_text("x")
    assert CLI.main(["fill", "--decision", d, "--archive-root", str(sw.root), "--slots-root",
                   str(sw.tmp / "a_file" / "kakuna_slots")]) == 3
    assert "[x77 slots] REFUSED: " in capsys.readouterr().err
    for argv in (["fill", *common], ["mark", "--amendment", "0" * 40, *common], ["mark", "--decision", d, *common]):
        with pytest.raises(SystemExit):
            CLI.main(argv)
