"""X76's probe at a SEVENTH target (``main.x76.probe``, X72's code under X76's probe spec): every restated value
against the PREREG's §10, §15 and §16, the frozen ``x76_rule.py`` (RUN, never imported by a tool) and X71's FROZEN
rule; the statistic against the frozen ``classify`` asked about seven targets; X74's three banked cells from its
verdict of record, X72's three under them, and every way either stops verifying; the plan and the driver over
synthetic run dirs with a recorded runner; the launch card. No game is played and nothing touches ``models/`` or the
real archive."""
from __future__ import annotations

import json
import random
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import best_response_gap as E
from main.x72 import finals as F
from main.x72 import probe as P
from main.x72.probe_test import (COMMIT, RECORD, _read_exploiter, _relist, _Runner, cells_of,  # noqa: F401
                                 reader, record, same)
from main.x74 import probe as CLI74
from main.x74 import spec as S74
from main.x76 import probe as CLI
from main.x76 import spec as S
from main.x76.finals_test import DIR, train_round, world, x74_world  # noqa: F401  (fixtures)
from utils.hashing import sha256_file
from utils.paths import repo_path

SEVEN = ("c0", "x67", "swap", "x70", "plat", "end", "end2")
X74_VERDICT = repo_path(CLI.X74_VERDICT)
BASE = {t: (0.065, 0.065) for t in SEVEN}
CLASSES = {"MORE-EXPLOITABLE", "LESS-EXPLOITABLE", "NOT-MORE-BY-BAR", "UNRESOLVED", "INCONCLUSIVE"}


def sp() -> P.ProbeSpec:
    return CLI.x76_probe_spec()


def classify(cells):
    return P.classify(cells, sp().targets, (sp().target_tag,))


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x76_rule.py"))


@pytest.fixture()
def seven(reader, monkeypatch):  # noqa: F811
    """X71's FROZEN rule asked about SEVEN targets: a third read whose arm is ``end2`` (patched in memory)."""
    R = reader.R
    monkeypatch.setitem(R.TARGETS, "plat", ("plat", "X72's read final of lineage 1", "X72"))
    monkeypatch.setitem(R.TARGETS, "end", ("end", "X74's read final of lineage 1", "X74"))
    monkeypatch.setitem(R.TARGETS, "end2", ("end2", "X76's read final of lineage 1", "X76"))
    monkeypatch.setitem(R.READS, 3, ("end2",))
    monkeypatch.setitem(R.READ_TARGETS, 3, SEVEN)
    return R


# ------------------------------------------------------------------------------------- the restated registration
def test_the_spec_is_x76s_seventh_target_and_x74s_and_x72s_probes_are_unchanged(rule):
    x = sp()
    assert (x.name, x.tag, x.prereg, x.target_tag, x.reported) == ("X76", "x76", S.PREREG, "end2", "end")
    assert x.targets == SEVEN and x.banked == SEVEN[:6] and x.lineage_seed == 7381 == min(S.SEEDS)
    assert [x.run_name(s) for s in P.SEEDS] == ["rb_x35_x71_end2_s7111", "rb_x35_x71_end2_s7112"]
    assert (x.schema("chunk"), x.schema("plan"), x.schema("verdict"), x.verdict_name, x.module) == (
        "x76_probe_chunk_v1", "x76_probe_plan_v1", "x76_probe_verdict_v1", "x76_probe_verdict.json",
        "main.x76.probe")
    assert round(P.mult(len(x.targets)), 3) == 2.365
    assert x.min_round == CLI.MIN_READ_ROUND == rule["MIN_READ_ROUND"] == 4
    assert x.lineage().max_rounds == rule["MAX_ROUNDS"] == 8 and x.lineage().seeds == rule["SEEDS"]
    assert x.upstream_verdict == (CLI.X74_VERDICT, CLI.X74_VERDICT_SHA256)
    # X74's spec is the banked chain's next link, and it and X72's are what they were: a probe at any round but 0
    y = x.upstream()
    assert (y.name, y.targets, y.target_tag, y.reported, y.min_round) == ("X74", SEVEN[:6], "end", "plat", 1)
    assert y.upstream_verdict == (CLI74.X72_VERDICT, CLI74.X72_VERDICT_SHA256) and round(P.mult(6), 3) == 2.447
    z = y.upstream()
    assert (z.name, z.targets, z.upstream, z.min_round) == ("X72", P.TARGETS, None, 1) and P.TARGETS == SEVEN[:5]


def test_the_registration_words_the_probe_as_the_spec_restates_it(rule):
    text = " ".join((DIR / "PREREG.md").read_text().split())
    for words in ("on ONE new target, tag `end2`: the read final of lineage 1 (seed 7381, the lowest, chosen now, by "
                  "rule), when the read round K is ≥ 4.",
                  "Two fresh responders, X71's seeds 7111 and 7112, runs `rb_x35_x71_end2_s7111` / `s7112`, at pin "
                  "`9e97cad5`",
                  "T is the archive copy.",
                  "X71's reader regime at X71's play commit `62c4fe05` (the Rust eval core on CPU, greedy against "
                  "greedy, seed 20261020; the target against itself 8,000 games, each responder's final against the "
                  "target 4,000: 16,000 games)",
                  "**D = L(`end2`) − L(`c0`)**, with X71's twelve banked cells, X72's three and X74's three reused "
                  "and never re-played",
                  "the responder variance is pooled over the SEVEN targets, multiplier t(0.975, 7) = 2.365",
                  "`MORE-EXPLOITABLE` (lower end > +0.05 pp), `LESS-EXPLOITABLE` (upper end < −0.05 pp), "
                  "`NOT-MORE-BY-BAR` (upper end < +5 − 0.05 pp), `UNRESOLVED`, `INCONCLUSIVE`; rule 8 at 0.05 pp",
                  "Also reported, no class: L(`end2`) − L(`end`), against X74's target.",
                  "`main.x74.probe` freezes six targets; a seventh adds X74's three banked cells to the pooled ones "
                  "and the tag `end2`",
                  "when the read round is ≥ 4, a post driver plays the three end crosses (§9) and the probe's two "
                  "responders (§10)",
                  "**A read round below 4 plays no Kakuna game and no probe under this registration**",
                  "X74's exploitability probe of one 460M final | D −2.00 pp [−5.34, +1.34], `NOT-MORE-BY-BAR`"):
        assert words in text, words
    assert P.PIN.startswith("9e97cad5") and COMMIT.startswith("62c4fe05") and P.CONTROL == "c0"
    assert (P.READ_SEED, P.G0, P.G, P.RULE8, P.BAR) == (20261020, 8000, 4000, 0.0005, 0.05)
    assert P.G0 + len(P.SEEDS) * P.G == 16_000 and P.LAUNCHER_FLAGS[-2:] == ("--pin-commit", P.PIN)
    # the class this tool writes is what the frozen rule's `verdict` takes as its second argument
    assert set(rule["PROBE_CLASSES"]) == CLASSES | {"NOT-READ"} and rule["MORE_EXPLOITABLE"] == "MORE-EXPLOITABLE"
    assert [rule["kakuna_read"](k) for k in (3, 4, 8)] == [False, True, True]
    # the registration's own power log is computed at the multiplier and the seven targets the spec pools
    log = (DIR / "probe_power.log").read_text()
    assert "7 targets in the read (c0, x67, swap, x70, X72's plat and X74's end banked; one new)" in log
    assert f"MULT = t(0.975, 7) = {P.mult(7):.3f}; G = 4,000, G0 = 8,000" in log


def test_the_responder_argv_is_the_frozen_rules_on_the_seventh_target_and_the_registrations_block(seven):
    block = (DIR / "PREREG.md").read_text().split("## 10.")[1].split("```")[1].split()
    for s in P.SEEDS:
        mine = P.responder_argv(s, "/a/r4/T/final_model.zip", 540_014_000, teams="a,b,c,d,e", spec=sp())
        assert mine == seven.responder_argv("end2", s, "/a/r4/T/final_model.zip", 540_014_000, teams="a,b,c,d,e")
        assert [t for t in block if t.startswith("--")] == [t for t in mine if t.startswith("--")][:-1]
        typed = {t: block[i + 1] for i, t in enumerate(block[:-1])
                 if t.startswith("--") and not block[i + 1].startswith(("--", "<"))}
        assert typed == {"--fork-lr": "5.6e-05", "--behaviour-check": "warn", "--checkpoint-every-steps": "1000000",
                         "--device": "cuda", "--ent-coef": "0.05", "--magnet-kl-coef": "0"}
        assert all(mine[mine.index(k) + 1] == v for k, v in typed.items())
        assert mine[mine.index("--model") + 1] == mine[mine.index("--exploiter") + 1] == "/a/r4/T/final_model.zip"
        assert mine[mine.index("--steps") + 1] == str(540_014_000 + 5_000_000)
        assert mine[mine.index("--seed") + 1] == str(s) and mine[-2:] == ["--run-name", f"rb_x35_x71_end2_s{s}"]
        assert "--trunk-precision" not in mine                    # §10's argv types none: a fork keeps its parent's
        assert P.launch_argv(s, "/a/T.zip", 1, teams="t", spec=sp()) == [
            "-m", "main.launcher", "--restart-interval-hours", "24", "--pin-commit", P.PIN,
            *P.responder_argv(s, "/a/T.zip", 1, teams="t", spec=sp())]
    with pytest.raises(P.ProbeRefused):
        P.responder_argv(7381, "/a/T.zip", 1, teams="a,b,c,d,e", spec=sp())


# ------------------------------------------------------------------------------------- X74's three banked cells
def test_x74s_three_banked_cells_are_its_verdict_of_record_beside_the_fifteen_it_pooled():
    """The REAL records (no stand-in): X74's ``end`` cells are the ones its committed verdict was classed on, that
    verdict's target is X76's round 0 of lineage 1, and the fifteen cells under them are what X74's probe reused."""
    doc = json.loads(X74_VERDICT.read_text())
    assert sha256_file(X74_VERDICT) == CLI.X74_VERDICT_SHA256
    assert X74_VERDICT.parent.parent == repo_path(S74.PREREG).parent
    b, b74, b71 = P.banked(spec=sp()), P.banked(spec=CLI74.x74_probe_spec()), P.banked()
    assert sorted(b["cells"]) == sorted(SEVEN[:6]) and sorted(b74["cells"]) == sorted(SEVEN[:5])
    assert {t: b["cells"][t] for t in SEVEN[:5]} == b74["cells"] and b["chunks"] == b74["chunks"] == b71["chunks"]
    assert {t: b["by_team"][t] for t in SEVEN[:5]} == b74["by_team"]
    assert b["cells"]["end"] == doc["cells"]["end"] and b["by_team"]["end"] == doc["by_team"]["end"]
    assert {t: b["cells"][t] for t in SEVEN[:6]} == doc["cells"]             # the eighteen, as X74 classed them
    assert [b["cells"]["end"][c]["attempted"] for c in P.CELLS] == [8000, 4000, 4000]
    assert b["upstream"] == {"verdict": CLI.X74_VERDICT, "sha256": CLI.X74_VERDICT_SHA256, "target": "end",
                             "round": 4, "target_sha256": S.PARENTS[7381][1], "upstream": b74["upstream"]}
    assert b74["upstream"] == doc["banked"]["upstream"] and b74["upstream"]["target"] == "plat"
    assert doc["plan"]["target_run"] == S.PARENTS[7381][0] and doc["cls"] == {"end": "NOT-MORE-BY-BAR"}
    assert b["play_commit"] == COMMIT == doc["plan"]["play_commit"] and b["team_paths"] == b71["team_paths"]
    # the shared code re-derives X74's verdict from its own cells: the PREREG's D -2.00 pp [-5.34, +1.34]
    again = P.classify(doc["cells"], SEVEN[:6], ("end",))
    a = again["arms"]["end"]
    assert same(again["arms"], doc["arms"]) and again["cls"] == doc["cls"]
    assert [round(100 * a[k], 2) for k in ("D", "lo", "hi")] == [-2.00, -5.34, 1.34]


def _edited(tmp_path, monkeypatch, edit):
    """X74's verdict with ``edit`` applied, named by the spec at ITS sha256 (so only the content checks speak)."""
    doc = json.loads(X74_VERDICT.read_text())
    edit(doc)
    f = tmp_path / "probe_verdict.json"
    f.write_text(json.dumps(doc))
    monkeypatch.setattr(CLI, "X74_VERDICT_SHA256", sha256_file(f))
    return f


def test_a_changed_x74_or_x72_verdict_is_refused_by_its_sha256(tmp_path, monkeypatch):
    f = tmp_path / "probe_verdict.json"
    f.write_text(X74_VERDICT.read_text().replace('"wins": 4234', '"wins": 4235'))
    with pytest.raises(P.ProbeRefused, match="no longer the verdict X76's tool names .* X74's banked record changed"):
        P.banked(spec=sp(), upstream_verdict=f)
    with pytest.raises(P.ProbeRefused, match="X74's probe verdict is missing"):
        P.banked(spec=sp(), upstream_verdict=tmp_path / "nowhere.json")
    assert sorted(P.banked(spec=sp(), upstream_verdict=X74_VERDICT)["cells"]) == sorted(SEVEN[:6])
    # the chain is walked: X72's verdict must still be the file X74's tool names, for X76's banked cells too
    monkeypatch.setattr(CLI74, "X72_VERDICT_SHA256", "0" * 64)
    with pytest.raises(P.ProbeRefused, match="no longer the verdict X74's tool names .* X72's banked record changed"):
        P.banked(spec=sp())


def test_a_changed_x71_record_is_refused_at_the_bottom_of_the_chain(record):  # noqa: F811
    """``record=`` (``--x71-record``) reaches X71's twelve cells through both upstream links."""
    assert P.banked(record, spec=sp())["cells"] == P.banked(spec=sp())["cells"]
    rel = "read/ledger/swap__r7112.json"
    chunk = json.loads((record / rel).read_text())
    chunk["counts"][sorted(chunk["counts"])[0]]["wins"] += 1
    (record / rel).write_text(json.dumps(chunk, sort_keys=True) + "\n")
    with pytest.raises(P.ProbeRefused, match="swap__r7112.json: no longer matches X71's SHA256SUMS"):
        P.banked(record, spec=sp())
    _relist(record, rel)                     # re-listed: X71's own verdict no longer sums to it
    with pytest.raises(P.ProbeRefused, match="X71's banked cells do not verify"):
        P.banked(record, spec=sp())
    assert sorted(P.banked(spec=sp())["cells"]) == sorted(SEVEN[:6])


@pytest.mark.parametrize("edit, why", [
    (lambda d: d.update(schema="x76_probe_verdict_v1"), "its schema and registration"),
    (lambda d: d.update(transport="showdown"), "its transport, regime and games"),
    (lambda d: d["games"].update(seed=1), "its transport, regime and games"),
    (lambda d: d["cells"]["c0"]["k0"].update(wins=1), "X71's twelve cells in it"),
    (lambda d: d["banked"].update(play_commit="0" * 40), "X71's chunks and play commit"),
    (lambda d: d["cells"]["plat"]["k0"].update(wins=4283), "the earlier probes' cells in it"),
    (lambda d: d["banked"]["upstream"].update(sha256="0" * 64), "and the verdict it read them from"),
    (lambda d: d["banked"].pop("upstream"), "and the verdict it read them from"),
    (lambda d: d["plan"].update(team_paths=[]), "its team files"),
    (lambda d: d["plan"].update(tag="plat"), "its target tag and plan"),
    (lambda d: d["cells"]["end"]["r7111"].update(attempted=3999), "its games attempted"),
    (lambda d: d["cells"]["end"].pop("r7112"), "its cells"),
    (lambda d: d["cells"]["end"]["k0"].update(wins=4235), "its by-team sums"),
    (lambda d: d["cells"].update(end2={}), "its targets"),
    (lambda d: d["cls"].update(end="INCONCLUSIVE"), "not a read target"),
])
def test_an_x74_verdict_that_is_not_the_same_game_as_the_fifteen_cells_is_refused(tmp_path, monkeypatch, edit, why):
    f = _edited(tmp_path, monkeypatch, edit)
    with pytest.raises(P.ProbeRefused, match=f"X74's banked cells of 'end' .* do not verify:(.|\n)*{why}"):
        P.banked(spec=sp(), upstream_verdict=f)


# ------------------------------------------------------------------------------------------------ the statistic
def _random_cells(rng: random.Random):
    out = {}
    for t in SEVEN:
        out[t] = {}
        gap = rng.choice((0.0, 0.03, 0.06, 0.09, 0.15, 0.30))        # the target's hole; a responder may miss it
        for cell, games in (("k0", P.G0), ("r7111", P.G), ("r7112", P.G)):
            n = games - (rng.choice((0, 0, 0, 3, 40, games // 3)) if rng.random() < 0.4 else 0)
            own = gap if rng.random() < 0.8 else rng.choice((0.0, 0.09))
            p = (0.47 if cell == "k0" else 0.47 + own) + rng.uniform(-0.01, 0.01)
            out[t][cell] = {"wins": min(n, round(p * n)), "finished": n, "attempted": games}
        if rng.random() < 0.03:
            del out[t][rng.choice(P.CELLS)]
    return out


def test_classify_at_seven_targets_is_the_frozen_classify_asked_about_a_seventh_target(seven, rule):
    rng = random.Random(7606)
    seen = set()
    for _ in range(600):
        cells = _random_cells(rng)
        mine, frozen = classify(cells), seven.classify(cells, 3)
        assert {k: v for k, v in frozen.items() if k not in ("schema", "read")} == mine
        seen.add((mine["cls"]["end2"], mine["why"].split(":")[0][:11]))
    assert {c for c, _ in seen} == CLASSES <= set(rule["PROBE_CLASSES"])
    assert ("INCONCLUSIVE", "the control") in seen and seven.mult(7) == P.mult(7)


@pytest.mark.parametrize("edit, cls", [
    ({}, "NOT-MORE-BY-BAR"),
    ({"end2": (0.165, 0.165)}, "MORE-EXPLOITABLE"),
    ({"end2": (-0.035, -0.035)}, "LESS-EXPLOITABLE"),
    ({"end2": (0.090, 0.090)}, "UNRESOLVED"),
    ({"end2": (0.245, 0.085)}, "UNRESOLVED"),              # +10 pp with a 16 pp split: the spread widens it
    ({"c0": (-0.025, -0.025), "end2": (0.165, 0.165)}, "INCONCLUSIVE"),     # the control did not respond
    ({"end": (0.165, 0.165)}, "NOT-MORE-BY-BAR"),          # X74's target's gap is not the arm's
    ({"plat": (0.165, 0.165)}, "NOT-MORE-BY-BAR"),         # nor X72's
])
def test_the_classes_at_seven_targets(seven, edit, cls):
    cells = cells_of(dict(BASE, **edit))
    got = classify(cells)
    assert got["cls"] == {"end2": cls} == seven.classify(cells, 3)["cls"]


def test_a_missing_cell_of_any_of_the_seven_targets_is_inconclusive():
    for tag in SEVEN:
        for cell in P.CELLS:
            cells = cells_of(BASE)
            del cells[tag][cell]
            got = classify(cells)
            assert got["cls"] == {"end2": "INCONCLUSIVE"} and f"{tag}/{cell}: missing" in got["why"]
            assert "arms" not in got and P.reported(got, spec=sp()) is None


def test_an_end_within_rule_8_of_a_boundary_satisfies_neither_side(seven):
    hit = {}
    for wins in range(round(0.52 * P.G), round(0.66 * P.G)):
        cells = cells_of(BASE)
        cells["end2"]["r7111"]["wins"] = cells["end2"]["r7112"]["wins"] = wins
        got = classify(cells)
        assert got["near_boundary"] == seven.classify(cells, 3)["near_boundary"]
        a = got["arms"]["end2"]
        for note in got["near_boundary"]:
            if "upper end" in note and note.endswith("+0.05"):
                assert abs(a["hi"] - P.BAR) <= P.RULE8 and got["cls"]["end2"] == "UNRESOLVED"
                hit["bar"] = True
            if "lower end" in note:
                assert abs(a["lo"]) <= P.RULE8 and got["cls"]["end2"] == "UNRESOLVED"
                hit["zero"] = True
        if not got["near_boundary"]:
            want = ("MORE-EXPLOITABLE" if a["lo"] > 0 else "LESS-EXPLOITABLE" if a["hi"] < 0
                    else "NOT-MORE-BY-BAR" if a["hi"] < P.BAR else "UNRESOLVED")
            assert got["cls"]["end2"] == want
    assert hit == {"bar": True, "zero": True}


def test_the_interval_pools_seven_targets_at_t_7_and_the_end_difference_is_reported_without_a_class():
    cells = cells_of(dict(BASE, end2=(0.115, 0.115), end=(0.085, 0.085)))
    got = classify(cells)
    p0, pc, pa, pe = 0.475, 0.565, 0.615, 0.585
    v0 = p0 * (1 - p0) / P.G0

    def var(p):
        return p * (1 - p) / P.G / 2 + v0

    m, se = P.mult(7), (var(pa) + var(pc)) ** 0.5
    a = got["arms"]["end2"]
    assert got["s2r"] == 0.0 and got["mult"] == m and round(m, 3) == 2.365 and sorted(got["targets"]) == sorted(SEVEN)
    assert (round(a["D"], 12), round(a["se"], 12)) == (0.05, round(se, 12))
    assert (round(a["lo"], 12), round(a["hi"], 12)) == (round(0.05 - m * se, 12), round(0.05 + m * se, 12))
    r = P.reported(got, spec=sp())
    se_r = (var(pa) + var(pe)) ** 0.5
    assert r["what"] == "L(end2) - L(end): reported, NO class" and set(r) == {"what", "D", "se", "lo", "hi"}
    assert (round(r["D"], 12), round(r["se"], 12)) == (0.03, round(se_r, 12))
    assert (round(r["lo"], 12), round(r["hi"], 12)) == (round(0.03 - m * se_r, 12), round(0.03 + m * se_r, 12))
    # the responder spread is pooled over the SEVEN targets: X74's or X72's target's split widens the arm's interval
    for other in ("end", "plat"):
        split = classify(cells_of(dict(BASE, end2=(0.115, 0.115), **{other: (0.145, -0.015)})))
        e = [split["targets"][t]["e"] for t in SEVEN]
        assert split["s2r"] == max(0.0, sum(e) / 7) / 2.0 > 0 and split["arms"]["end2"]["se"] > a["se"]


def test_the_real_eighteen_banked_cells_pool_with_a_new_target_over_seven():
    """The eighteen REAL banked cells and a stand-in ``end2``: the pooled variance is the mean of SEVEN targets' e."""
    b = P.banked(spec=sp())
    cells = dict(b["cells"], **cells_of({"end2": (0.07, 0.07)}, g0=0.02))
    got = classify(cells)
    e = [got["targets"][t]["e"] for t in SEVEN]
    assert got["s2r"] == max(0.0, sum(e) / 7) / 2.0 and round(got["mult"], 3) == 2.365
    assert round(100 * got["control_L"], 2) == 5.66 and got["cls"]["end2"] != "INCONCLUSIVE"
    six = P.classify(b["cells"], SEVEN[:6], ("end",))            # X74's own read of the same eighteen: six targets
    assert {t: got["targets"][t] for t in SEVEN[:6]} == six["targets"] and six["mult"] == P.mult(6)


# ------------------------------------------------------------------------------------- the plan and the driver
def _responder(models: Path, seed: int, t: F.Final, **edit) -> Path:
    d = models / sp().run_name(seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"end2 responder {seed}".encode())
    md = {"num_timesteps": edit.get("step", t.step + P.L_RESP + 19_000), "ent_coef": edit.get("ent", 0.05),
          "magnet_kl_coef": edit.get("magnet", 0.0), "cli_args": {"seed": edit.get("cli_seed", seed)},
          "pin_history": [{"git_hash": p} for p in edit.get("pins", [P.PIN])],
          "lineage": {"role": "exploiter", "fork_parent": {"sha256": edit.get("parent", t.sha256)}}}
    (d / "metadata.json").write_text(json.dumps(md))
    rec = {"target_file": edit.get("target_file", t.path), "fork_step": edit.get("fork_step", t.step),
           "archetype": "offense", "teams": P.banked()["team_paths"]}
    (d / "exploiter_record.json").write_text(json.dumps(rec))
    return d


@pytest.fixture()
def probe_world(world, monkeypatch, tmp_path):  # noqa: F811
    """X76's rounds 3, 4 and 5 archived, lineage 1's round-4 copy the target, its two ``end2`` responders finished."""
    models, root = world
    for k in (3, 4, 5):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=S.x76_spec())
    monkeypatch.setattr(E, "read_exploiter", _read_exploiter)
    real = E.load_teamsets       # the committed teamsets file exists in THIS checkout only, not in the stand-in play dir
    monkeypatch.setattr(E, "load_teamsets", lambda path=None: real(path) if Path.cwd() == repo_path() else {})
    t = P.target_final(4, archive_root=root, models_dir=models, spec=sp())
    for s in P.SEEDS:
        _responder(models, s, t)
    play = tmp_path / "play"
    (play / "src").mkdir(parents=True)

    def drive(run, work="work", k=4, **kw):
        return P.drive(k, play, tmp_path / work, archive_root=root, models_dir=models, run=run, py="PY",
                       cpus="5-7", spec=sp(), **kw)

    return SimpleNamespace(models=models, root=root, t=t, drive=drive, play=play, work=tmp_path / "work")


def test_the_plan_names_x76s_archive_copy_and_the_two_end2_responders(probe_world):
    w, t = probe_world, probe_world.t
    assert t.source == "archive" and t.path == str(w.root / "r4" / "rb_x76_swapdose_s7381" / "final_model.zip")
    assert 540_000_170 <= t.step < 560_000_170
    p = P.plan(4, archive_root=w.root, models_dir=w.models, spec=sp())
    assert (p["schema"], p["tag"], p["round"], p["target"], p["target_step"], p["target_sha256"], p["target_run"]) == (
        "x76_probe_plan_v1", "end2", 4, t.path, t.step, t.sha256, "rb_x76_swapdose_s7381")
    assert p["cells"]["k0"] == {"path": t.path, "sha256": t.sha256, "games_per_team": 1600}
    for s in P.SEEDS:
        f = w.models / f"rb_x35_x71_end2_s{s}" / "final_model.zip"
        assert p["cells"][f"r{s}"] == {"path": str(f), "sha256": sha256_file(f), "games_per_team": 800}
    assert p["play_commit"] == COMMIT and sum(P.want(p, c, spec=sp())["games_per_team"] * 5 for c in P.CELLS) == 16_000
    want = P.want(p, "k0", spec=sp())
    assert (want["schema"], want["target_tag"], want["seed"], want["regime"]) == (
        "x76_probe_chunk_v1", "end2", 20261020, "greedy-vs-greedy")
    # X74's probe finds no target of its own under X76's archive, and X74's responders are not X76's
    with pytest.raises(P.ProbeRefused, match="rb_x74_swapdose_s7371 r4: no finals.json"):
        P.plan(4, archive_root=w.root, models_dir=w.models, spec=CLI74.x74_probe_spec())
    for edit, why in (({"fork_step": t.step - 1}, "forked at"), ({"magnet": 0.05}, "magnet_kl_coef 0.05"),
                      ({"pins": ["0" * 40]}, "trained at pin"), ({"step": t.step + P.L_RESP - 1}, "not \\+5,000,000"),
                      ({"parent": "0" * 64}, "forked from a file with sha256")):
        _responder(w.models, 7112, t, **edit)
        with pytest.raises(P.ProbeRefused, match=f"rb_x35_x71_end2_s7112: .*{why}"):
            P.plan(4, archive_root=w.root, models_dir=w.models, spec=sp())


def test_a_read_round_below_4_or_past_8_has_no_probe_and_an_odd_read_round_has_one(probe_world, capsys):
    """PREREG §10 / §16 step 7: no probe below read round 4. Round 3 IS archived here: the refusal is the round's,
    never a missing file's. An ``ENT-FLOOR`` stop can name an odd read round (5, 7): its target is that round's."""
    w = probe_world
    assert F.load_final(3, 7381, root=w.root, models_dir=w.models, spec=S.x76_spec()).round == 3
    kw = dict(archive_root=w.root, models_dir=w.models, spec=sp())
    for k in (0, 1, 2, 3, 9):
        for call in (lambda: P.plan(k, **kw), lambda: P.card(k, py="PY", **kw), lambda: P.target_final(k, **kw)):
            with pytest.raises(P.ProbeRefused, match=f"round {k} is not one of 4..8 .*when the read round is below 4 "
                                                     f"no probe is played"):
                call()
        assert w.drive(_Runner(), work=f"low{k}", k=k) == 3
        assert CLI.main(["argv", "--round", str(k), "--seed", "7111", "--archive-root", str(w.root),
                         "--models-dir", str(w.models)]) == 3
    capsys.readouterr()
    t5 = P.target_final(5, **kw)
    assert t5.round == 5 and t5.path == str(w.root / "r5" / "rb_x76_swapdose_s7381" / "final_model.zip")
    assert 560_000_170 <= t5.step < 580_000_170
    with pytest.raises(P.ProbeRefused, match="rb_x76_swapdose_s7381 r6: no finals.json"):
        P.target_final(6, **kw)
    # X74's probe, the same code, still takes any round but 0 of its own four
    with pytest.raises(P.ProbeRefused, match="round 0 is not one of 1..4 .*when the read round is 0 no probe is played"):
        P.target_final(0, archive_root=w.root, models_dir=w.models, spec=CLI74.x74_probe_spec())


def test_drive_plays_the_three_cells_and_writes_x76s_verdict_over_seven_targets_once(probe_world, rule):
    w, run = probe_world, _Runner()
    assert w.drive(run) == 0 and [c for c, _a, _k in run.played] == ["k0", "r7111", "r7112"]
    for cell, argv, kw in run.played:
        out = w.work / "ledger" / f"end2__{cell}.json"
        assert argv == ["nice", "-n", "19", "taskset", "-c", "5-7", str(repo_path("scripts", "ops", "mem_cap.sh")),
                        "--name", f"x76_probe_end2__{cell}", "--max-run-s", "7200", "8", "PY", "-P",
                        str(Path(P.__file__).with_name("probe_play.py")), "--want",
                        str(w.work / "ledger" / f"want_{cell}.json"), "--out", str(out), "--checkout", str(w.play)]
        env = kw["env"]
        assert kw["cwd"] == str(w.play) and (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"]) == (
            str(w.play / "src"), "", "1") and "GEN3AI_TEST_ALLOW_GPU" not in env
    assert not (w.work / P.VERDICT).exists() and not (w.work / "x74_probe_verdict.json").exists()
    doc = json.loads((w.work / "x76_probe_verdict.json").read_text())
    b = P.banked(spec=sp())
    assert (doc["schema"], doc["round"], doc["prereg"]) == ("x76_probe_verdict_v1", 4, S.PREREG)
    assert sorted(doc["cells"]) == sorted(SEVEN) and {t: doc["cells"][t] for t in SEVEN[:6]} == b["cells"]
    assert doc["cells"]["end2"]["k0"] == {"wins": 3800, "finished": 8000, "attempted": 8000, "ties": 0}
    assert [doc["cells"]["end2"][c]["attempted"] for c in P.CELLS] == [8000, 4000, 4000]
    assert doc["cls"] == {"end2": "NOT-MORE-BY-BAR"} and round(doc["mult"], 3) == 2.365
    assert doc["cls"]["end2"] in rule["PROBE_CLASSES"]
    assert same(doc, dict(classify(doc["cells"]), **{k: doc[k] for k in (
        "schema", "prereg", "round", "cells", "reported", "by_team", "transport", "regime", "plan", "banked")}))
    assert doc["banked"] == {"record": P.X71_RECORD, "play_commit": COMMIT, "chunks": b["chunks"],
                             "upstream": b["upstream"]}
    assert doc["banked"]["upstream"]["target"] == "end" and doc["banked"]["upstream"]["upstream"]["target"] == "plat"
    assert doc["reported"]["what"] == "L(end2) - L(end): reported, NO class" and sorted(doc["by_team"]) == sorted(SEVEN)
    log = (w.work / "run.log").read_text()
    assert "[x76 probe] round 4: NOT-MORE-BY-BAR" in log and "D = L(end2) - L(c0) = " in log
    assert "t(0.975, 7) = 2.365" in log and "reported, no class: L(end2) - L(end) = " in log
    assert "x74 probe" not in log and "x72 probe" not in log
    before = (w.work / "x76_probe_verdict.json").read_bytes()
    again = _Runner(rates={"r7111": 0.9})
    assert w.drive(again) == 0 and again.played == [] and (w.work / "x76_probe_verdict.json").read_bytes() == before


@pytest.mark.parametrize("rates, lost, cls, code", [
    ({"r7111": 0.60, "r7112": 0.60}, {}, "MORE-EXPLOITABLE", 0),
    ({"r7111": 0.45, "r7112": 0.45}, {}, "LESS-EXPLOITABLE", 0),
    ({"r7111": 0.557, "r7112": 0.557}, {}, "UNRESOLVED", 0),
    ({}, {"k0": 401}, "INCONCLUSIVE", 6),              # > 25 % of the target's own games did not finish
])
def test_drive_returns_the_class_the_cells_earn(probe_world, rates, lost, cls, code):
    assert probe_world.drive(_Runner(rates=rates, lost=lost)) == code
    doc = json.loads((probe_world.work / "x76_probe_verdict.json").read_text())
    assert doc["cls"] == {"end2": cls} and (doc["reported"] is None) == (cls == "INCONCLUSIVE")
    assert probe_world.drive(_Runner()) == code                # the banked verdict's code, nothing replayed


def test_drive_resumes_holds_at_another_commit_and_refuses_another_registrations_chunk(probe_world):
    w = probe_world
    assert w.drive(_Runner(head="333a73ddda7829b9ccdf9e17ef04624eb40edeba"), work="held") == 5
    assert "(one playing commit for the seven targets)" in (w.work.parent / "held" / "run.log").read_text()
    first = _Runner(rc={"r7111": 1})
    assert w.drive(first) == 4 and [c for c, _a, _k in first.played] == ["k0", "r7111"]
    k0 = (w.work / "ledger" / "end2__k0.json").read_bytes()
    chunk = json.loads(k0)
    (w.work / "ledger" / "end2__r7111.json").write_text(json.dumps(dict(chunk, cell="r7111",
                                                                       schema="x74_probe_chunk_v1")))
    assert w.drive(_Runner()) == 3 and "banked for another read" in (w.work / "run.log").read_text()
    (w.work / "ledger" / "end2__r7111.json").unlink()
    second = _Runner(rates={"k0": 0.9})
    assert w.drive(second) == 0 and [c for c, _a, _k in second.played] == ["r7111", "r7112"]
    assert (w.work / "ledger" / "end2__k0.json").read_bytes() == k0
    # a finished work dir is DONE, whatever round a later call names: nothing is played over it
    other = _Runner()
    assert w.drive(other, k=5) == 0 and other.played == []       # the verdict is written ONCE: round 4's stands
    assert json.loads((w.work / "x76_probe_verdict.json").read_text())["round"] == 4


def test_a_rehearsal_never_yields_a_verdict(probe_world):
    w = probe_world
    assert w.drive(_Runner(), rehearsal_games=4) == 0
    assert json.loads((w.work / "rehearsal.json").read_text())["schema"] == "x76_probe_rehearsal_v1"
    assert json.loads((w.work / "rehearsal_ledger" / "end2__k0.json").read_text())["schema"] == \
        "x76_probe_rehearsal_chunk_v1"
    assert not (w.work / "x76_probe_verdict.json").exists() and not (w.work / "ledger").exists()


# ------------------------------------------------------------------------------------- the launch card, the CLI
def test_the_card_prints_both_launch_lines_and_runs_each_dry_run(probe_world, capsys):
    w, calls = probe_world, []
    refusals = ("  cuda devices : ✗ REFUSED (FATAL_CONFIG): CUDA_VISIBLE_DEVICES='' hides every GPU\n"
                "  inherited nice : ✗ REFUSED (FATAL_CONFIG): this shell runs at nice 19\n"
                "  ✗ DRY RUN — this command would NOT launch. Nothing was created or modified.\n")

    def run(argv, **kw):
        calls.append((list(argv), kw))
        return SimpleNamespace(returncode=3 if len(calls) == 1 else 0, stdout=refusals if len(calls) == 1 else "ok\n",
                               stderr="")

    kw = dict(archive_root=w.root, models_dir=w.models, py="PY", spec=sp())
    assert P.card(4, run=run, **kw) == 0 and calls == []            # no --dry-run: nothing is run
    out = capsys.readouterr().out
    teams = ",".join(P.banked()["team_paths"])
    for s in P.SEEDS:
        argv = P.responder_argv(s, w.t.path, w.t.step, teams=teams, spec=sp())
        line = " ".join(["PY", "-m", "main.launcher", "--restart-interval-hours", "24", "--pin-commit", P.PIN, *argv])
        assert f"# rb_x35_x71_end2_s{s}\nlaunch : {line}\n" in out
        assert f"dry run: PY -m main.launcher --dry-run --restart-interval-hours 24 --pin-commit {P.PIN} " in out
        assert f"G6     : PY -m main.x76.probe record-check --seed {s}" in out
    assert f"target 'end2' = {w.t.path}" in out and f"sha256 {w.t.sha256}" in out
    assert f"responders +5,000,000 to {w.t.step + 5_000_000:,} at pin 9e97cad5" in out
    assert P.card(4, dry_run=True, run=run, **kw) == 3              # one dry run refused: the card says by what
    out = capsys.readouterr().out
    assert [a for a, _k in calls] == [["PY", *P.launch_argv(s, w.t.path, w.t.step, teams=teams, dry_run=True,
                                                            spec=sp())] for s in P.SEEDS]
    assert "rb_x35_x71_end2_s7111: the dry run exited 3; refused by: cuda devices, inherited nice\n" in out
    assert out.rstrip().endswith("rb_x35_x71_end2_s7112: the dry run exited 0")


def test_the_x76_cli_prints_the_argv_judges_the_record_and_is_bound_to_x76(probe_world, capsys, monkeypatch, tmp_path):
    w = probe_world
    monkeypatch.chdir(tmp_path)
    common = ["--archive-root", str(w.root), "--models-dir", str(w.models)]
    assert CLI.main(["argv", "--round", "4", "--seed", "7112", *common]) == 0
    argv = capsys.readouterr().out.split()
    assert argv == P.responder_argv(7112, w.t.path, w.t.step, teams=",".join(P.banked()["team_paths"]), spec=sp())
    assert argv[-1] == "rb_x35_x71_end2_s7112" and argv[argv.index("--model") + 1] == w.t.path
    assert CLI.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 0
    assert "[x76 probe] rb_x35_x71_end2_s7111: the record holds the typed recipe (G6)" in capsys.readouterr().out
    assert CLI.main(["record-check", "--seed", "7111", "--models-dir", str(tmp_path)]) == 5
    capsys.readouterr()
    assert CLI.main(["plan", "--round", "4", *common]) == 0
    assert json.loads(capsys.readouterr().out)["tag"] == "end2"
    assert CLI.main(["plan", "--round", "6", *common]) == 3 and "[x76 probe] REFUSED" in capsys.readouterr().err
    assert CLI.main(["plan", "--round", "3", *common]) == 3
    assert "round 3 is not one of 4..8" in capsys.readouterr().err
    # X74's and X72's CLIs read their own runs: X76's responders are not theirs
    assert CLI74.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 5
    assert P.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 5
