"""X77's probe at an EIGHTH target with the seven-target fallback (``main.x77.probe``, X72's code under the spec
PREREG §10's pooling RULE chooses): every restated value against the PREREG's §10, §15 and §16, the frozen
``x77_rule.py`` (RUN, never imported by a tool), the registration's ``probe_power.log`` and X71's FROZEN rule asked
about eight and about seven targets; every branch of the rule on a scratch git repository (no verdict, one good
verdict, each way it fails a check, a dirty copy, two candidates, a file that is not committed); the choice frozen
by a work dir's plan; the plan and the driver over synthetic run dirs with a recorded runner; the launch card. No
game is played and nothing touches ``models/``, the real archive or this repository's history."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import best_response_gap as E
from main.x72 import finals as F
from main.x72 import probe as P
from main.x72.probe_test import (COMMIT, RECORD, _read_exploiter, _relist, _Runner, cells_of,  # noqa: F401
                                 reader, record, same)
from main.x74 import probe as CLI74
from main.x76 import probe as CLI76
from main.x76 import spec as S76
from main.x76.finals_test import OVER, x74_world  # noqa: F401  (x74_world: a fixture X76's world asks for by name)
from main.x76.finals_test import train_round as train_x76_round
from main.x76.finals_test import world as x76_world  # noqa: F401  (a fixture, under another name: X76's world)
from main.x77 import probe as CLI
from main.x77 import spec as S
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path(S.PREREG).parent
SEVEN = ("c0", "x67", "swap", "x70", "plat", "end", "end3")
EIGHT = ("c0", "x67", "swap", "x70", "plat", "end", "end2", "end3")
TARGETS = {8: EIGHT, 7: SEVEN}
CLASSES = {"MORE-EXPLOITABLE", "LESS-EXPLOITABLE", "NOT-MORE-BY-BAR", "UNRESOLVED", "INCONCLUSIVE"}
GIT = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
#: X76's round-8 finals' step in the stand-ins: round 8's target and the stand-ins' overshoot
X76_R8_STEP = 620_000_170 + OVER
VERDICT = f"{CLI.X76_DIR}/record/probe_verdict.json"
#: a committer date with an offset, which every git prints the same way under ``%cI``
WHEN = "2026-12-19T03:04:05+01:00"
#: read once a process (X71's chunks are large): the team files X71's cells were played on, and X76's stand-in probe
#: verdict by its target's sha256 (the stand-in finals' bytes, so their sha256, are the same in every tmp dir)
_TEAM_PATHS: list = []
_X76_READ: dict = {}


def team_paths() -> list:
    if not _TEAM_PATHS:
        _TEAM_PATHS.extend(P.banked()["team_paths"])
    return list(_TEAM_PATHS)


def block(n: int, **x76) -> dict:
    """A stand-in pooling choice (the statistic's tests need the spec, not the repository)."""
    return CLI._block(n, "a test's choice", dict({"path": VERDICT, "sha256": "0" * 64}, **x76) if n == 8 else None,
                      "0" * 40)


def sp(n: int = 8) -> P.ProbeSpec:
    return CLI.x77_probe_spec(block(n))


def classify(cells, n: int):
    return P.classify(cells, sp(n).targets, (sp(n).target_tag,))


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x77_rule.py"))


@pytest.fixture(params=[8, 7])
def asked(request, reader, monkeypatch):  # noqa: F811
    """X71's FROZEN rule asked about EIGHT and about SEVEN targets: a third read whose arm is ``end3`` (patched in
    memory). ``asked.n`` is the number of targets, ``asked.R`` the frozen rule."""
    R = reader.R
    for tag, who in (("plat", "X72"), ("end", "X74"), ("end2", "X76"), ("end3", "X77")):
        monkeypatch.setitem(R.TARGETS, tag, (tag, f"{who}'s read final of lineage 1", who))
    monkeypatch.setitem(R.READS, 3, ("end3",))
    monkeypatch.setitem(R.READ_TARGETS, 3, TARGETS[request.param])
    return SimpleNamespace(R=R, n=request.param, targets=TARGETS[request.param],
                           base={t: (0.065, 0.065) for t in TARGETS[request.param]})


# ------------------------------------------------------------------------------------- the restated registration
def test_the_spec_is_x77s_eighth_target_under_either_pooling_and_the_earlier_probes_are_unchanged(rule):
    for n, banked, also in ((8, EIGHT[:7], ("end2",)), (7, SEVEN[:6], ())):
        x = sp(n)
        assert (x.name, x.tag, x.prereg, x.target_tag, x.reported, x.also_reported) == (
            "X77", "x77", S.PREREG, "end3", "end", also)
        assert x.targets == TARGETS[n] and x.banked == banked and x.lineage_seed == 7391 == min(S.SEEDS)
        assert [x.run_name(s) for s in P.SEEDS] == ["rb_x35_x71_end3_s7111", "rb_x35_x71_end3_s7112"]
        assert (x.schema("chunk"), x.schema("plan"), x.schema("verdict"), x.verdict_name, x.module) == (
            "x77_probe_chunk_v1", "x77_probe_plan_v1", "x77_probe_verdict_v1", "x77_probe_verdict.json",
            "main.x77.probe")
        assert x.min_round == CLI.MIN_READ_ROUND == rule["MIN_READ_ROUND"] == 4
        assert x.lineage().max_rounds == rule["MAX_ROUNDS"] == 8 and x.lineage().seeds == rule["SEEDS"]
        assert x.pooling["targets"] == n == len(x.targets) and x.pooling["multiplier"] == P.mult(n)
    assert (round(P.mult(8), 3), round(P.mult(7), 3)) == (2.306, 2.365)
    # EIGHT: X76's probe is the chain's last link, at the verdict the rule found; SEVEN: the chain ENDS at X74's
    # link, the very one X76's own spec names
    assert sp(8).upstream().name == "X76" and sp(8).upstream_verdict == (VERDICT, "0" * 64)
    assert sp(7).upstream().name == "X74" and sp(7).upstream_verdict == (CLI76.X74_VERDICT, CLI76.X74_VERDICT_SHA256)
    assert sp(7).upstream_verdict == CLI76.x76_probe_spec().upstream_verdict
    # what x77_rule.py's `verdict` and `launch-condition` identify the two probes by
    assert rule["PROBE"] == {"schema": sp().schema("verdict"), "tag": CLI.TAG, "slot": "end_s7391",
                             "prereg": S.PREREG}
    x76 = CLI76.x76_probe_spec()
    assert rule["X76_PROBE"] == {"schema": x76.schema("verdict"), "tag": x76.target_tag, "slot": CLI.X76_SLOT,
                                 "prereg": x76.prereg}
    assert rule["X76_DIR"] == repo_path(CLI.X76_DIR) and rule["X76_SLOTS"] == repo_path(CLI.X76_SLOTS)
    assert (rule["X76_SLOTS_SHA256"], rule["X76_READ_ROUND"]) == (CLI.X76_SLOTS_SHA256, CLI.X76_READ_ROUND)
    assert CLI.X76_READ_ROUND == S.ROUND0_FROM_ROUND == 8 and x76.lineage_seed == 7381
    # the REAL committed slots file: X76's probe's target is X77's round 0 of lineage 1
    assert CLI.x76_read_final_sha256(repo_path()) == S.PARENTS[7391][1] == json.loads(
        repo_path(CLI.X76_SLOTS).read_text())["slots"]["end_s7381"]
    assert set(rule["PROBE_CLASSES"]) == set(CLI.READ_CLASSES) | {"INCONCLUSIVE", "NOT-READ"} == CLASSES | {"NOT-READ"}
    # X76's, X74's and X72's specs are what they were: no second difference, no pooling block
    for y, targets in ((x76, EIGHT[:7]), (CLI74.x74_probe_spec(), EIGHT[:6]), (P.x72_probe_spec(), EIGHT[:5])):
        assert (y.targets, y.also_reported, y.pooling) == (targets, None, None)
    assert P._COUNT[8] == "eight" and P._COUNT[7] == "seven"


def test_the_spec_with_no_pooling_choice_is_the_cards_and_refuses_every_read():
    x = CLI.x77_probe_spec()
    assert (x.name, x.target_tag, x.min_round, x.lineage_seed, x.pooling) == ("X77", "end3", 4, 7391, None)
    assert x.run_name(7112) == "rb_x35_x71_end3_s7112"
    for call in (lambda: x.targets, lambda: P.banked(spec=x),
                 lambda: P.verdict({"rehearsal": False}, Path("."), spec=x)):
        with pytest.raises(P.ProbeRefused, match="pools eight or seven targets by PREREG §10's rule"):
            call()
    for bad in ({"targets": 6, "x76_cells": "not pooled"}, {"targets": 8, "x76_cells": "pooled", "x76_verdict": None},
                {"targets": 7, "x76_cells": "pooled"}, {"targets": 8, "x76_cells": "not pooled"}, {}):
        with pytest.raises(P.ProbeRefused, match="not a pooling choice this tool records"):
            CLI.x77_probe_spec(bad)


def test_the_registration_words_the_probe_as_the_tool_restates_it(rule):
    text = " ".join((DIR / "PREREG.md").read_text().split())
    for words in ("on ONE new target, tag `end3`: the read final of lineage 1 (seed 7391, the lowest, chosen now, by "
                  "rule), when the read round K is ≥ 4.",
                  "Two fresh responders, X71's seeds 7111 and 7112, runs `rb_x35_x71_end3_s7111` / `s7112` (unused "
                  "at the registration), at pin `9e97cad5`",
                  "T is the archive copy.",
                  "X71's reader regime at X71's play commit `62c4fe05` (the Rust eval core on CPU, greedy against "
                  "greedy, seed 20261020; the target against itself 8,000 games, each responder's final against the "
                  "target 4,000: 16,000 games)",
                  "**D = L(`end3`) − L(`c0`)**, with every banked cell reused and never re-played.",
                  "`MORE-EXPLOITABLE` (lower end > +0.05 pp), `LESS-EXPLOITABLE` (upper end < −0.05 pp), "
                  "`NOT-MORE-BY-BAR` (upper end < +5 − 0.05 pp), `UNRESOLVED`, `INCONCLUSIVE`; rule 8 at 0.05 pp.",
                  "**How many targets are pooled is decided by a rule, now, because X76's probe was unread at the "
                  "registration.** The responder variance is pooled over X71's four targets, X72's `plat`, X74's "
                  "`end`, and:",
                  "- **EIGHT targets**, multiplier t(0.975, 8) = 2.306, with X76's three `end2` cells, **iff** X76's "
                  "probe verdict of record is committed under X76's measurement directory when X77's arm stops, its "
                  "class is not `INCONCLUSIVE`, and it verifies as the same game (the banked chain's check, as "
                  "`main.x76.probe` checks X74's);",
                  "- **SEVEN targets**, multiplier t(0.975, 7) = 2.365, without them, otherwise.",
                  "Which of the two applied is recorded in the probe's verdict. Also reported, no class: L(`end3`) − "
                  "L(`end2`) when X76's cells are pooled, and L(`end3`) − L(`end`).",
                  "`x77_rule.py verdict` takes the probe's verdict file and refuses one that is not X77's probe "
                  "(schema `x77_probe_verdict_v1`, this file as its prereg, target tag `end3`, not a rehearsal) of "
                  "the read round K whose target hashes to `slots_K<K>.json`'s `end_s7391`.",
                  "**NOT built: `main.x77.probe`.** A `ProbeSpec` with tag `end3`, lineage 7391, `upstream` = X76's "
                  "probe spec and X76's committed verdict (which did not exist at this registration), `min_round` 4, "
                  "AND §10's fallback to seven targets, which the banked chain's \"any link that no longer verifies "
                  "is a refusal\" does not do today. Its verdict file must keep the shared code's shape (`schema`, "
                  "`prereg`, `round`, `cls`, `plan.tag`, `plan.rehearsal`, `plan.round`, `plan.target_sha256`), "
                  "which `x77_rule.py verdict` reads.",
                  "After it, when the read round is ≥ 4, a post driver plays the end crosses (§9) and the probe's "
                  "two responders (§10), each with its own dry run, disk check and X71's G6 record check. Below 4: "
                  "nothing more on the card."):
        assert words in text, words
    assert P.PIN.startswith("9e97cad5") and COMMIT.startswith("62c4fe05") and P.CONTROL == "c0"
    assert (P.READ_SEED, P.G0, P.G, P.RULE8, P.BAR) == (20261020, 8000, 4000, 0.0005, 0.05)
    assert P.G0 + len(P.SEEDS) * P.G == 16_000 and P.LAUNCHER_FLAGS[-2:] == ("--pin-commit", P.PIN)
    assert (CLI.TAG, CLI.REPORTED, CLI76.TAG, CLI.RULE) == ("end3", "end", "end2", "PREREG §10")
    assert [rule["kakuna_read"](k) for k in (3, 4, 8)] == [False, True, True]


def test_the_registrations_power_log_is_computed_at_the_two_poolings_the_rule_can_choose():
    """``probe_power.log``: X71's own ``simulate`` at eight and at seven targets. Its headers name the targets and
    multipliers the two specs pool, the PREREG's table quotes its half-widths, and the zero-spread half-width this
    module's statistic gives on the anchor's expected cells lies just under each simulated median (which carries
    the noise of the estimated spread)."""
    log = (DIR / "probe_power.log").read_text()
    text = " ".join((DIR / "PREREG.md").read_text().split())
    heads = {8: "8 targets in the read (c0, x67, swap, x70, X72's plat, X74's end and X76's end2 banked; one new)",
             7: "7 targets in the read (the FALLBACK: X76's end2 not pooled; c0, x67, swap, x70, X72's plat and X74's "
                "end banked; one new)"}
    half = {}
    for n in (8, 7):
        assert f"{heads[n]}, MULT = t(0.975, {n}) = {P.mult(n):.3f}; G = 4,000, G0 = 8,000" in log
        part = log.split(heads[n])[1].split("X77's probe")[0]
        rows = [ln.split() for ln in part.splitlines() if "pp |" in ln]
        half[n] = {r[0]: float(r[-2]) for r in rows if r[1] == "+0.0pp"}
        assert sorted(half[n]) == ["0.0pp", "1.0pp", "2.0pp", "3.0pp"] and len(rows) == 20
        # the anchor: the target's own rate -2.50 pp, a responder's +9.00 pp, no spread between the two responders
        assert "gap(0) -2.50 pp, learned at 5M +9.00 pp" in log
        got = classify(cells_of({t: (0.09, 0.09) for t in TARGETS[n]}), n)
        a = got["arms"]["end3"]
        mine = 100 * (a["hi"] - a["lo"]) / 2
        assert got["s2r"] == 0.0 and 0 < half[n]["0.0pp"] - mine < 0.03, (n, mine)
    assert (half[8]["0.0pp"], half[7]["0.0pp"]) == (2.57, 2.63)
    for spread, row in (("0", "0.0pp"), ("1 pp", "1.0pp"), ("2 pp", "2.0pp")):
        assert f"| {spread} | {half[8][row]:.2f} / {half[7][row]:.2f} pp |" in text


def test_the_responder_argv_is_the_frozen_rules_on_the_eighth_target_and_the_registrations_block(asked):
    block_ = (DIR / "PREREG.md").read_text().split("## 10.")[1].split("```")[1].split()
    for x in (sp(asked.n), CLI.x77_probe_spec()):
        for s in P.SEEDS:
            mine = P.responder_argv(s, "/a/r4/T/final_model.zip", 700_014_000, teams="a,b,c,d,e", spec=x)
            assert mine == asked.R.responder_argv("end3", s, "/a/r4/T/final_model.zip", 700_014_000,
                                                  teams="a,b,c,d,e")
            assert [t for t in block_ if t.startswith("--")] == [t for t in mine if t.startswith("--")][:-1]
            typed = {t: block_[i + 1] for i, t in enumerate(block_[:-1])
                     if t.startswith("--") and not block_[i + 1].startswith(("--", "<"))}
            assert typed == {"--fork-lr": "5.6e-05", "--behaviour-check": "warn",
                             "--checkpoint-every-steps": "1000000", "--device": "cuda", "--ent-coef": "0.05",
                             "--magnet-kl-coef": "0"}
            assert all(mine[mine.index(k) + 1] == v for k, v in typed.items())
            assert mine[mine.index("--model") + 1] == mine[mine.index("--exploiter") + 1] == "/a/r4/T/final_model.zip"
            assert mine[mine.index("--steps") + 1] == str(700_014_000 + 5_000_000)
            assert mine[mine.index("--seed") + 1] == str(s) and mine[-2:] == ["--run-name", f"rb_x35_x71_end3_s{s}"]
            assert "--trunk-precision" not in mine                # §10's argv types none: a fork keeps its parent's
            assert P.launch_argv(s, "/a/T.zip", 1, teams="t", spec=x) == [
                "-m", "main.launcher", "--restart-interval-hours", "24", "--pin-commit", P.PIN,
                *P.responder_argv(s, "/a/T.zip", 1, teams="t", spec=x)]
        with pytest.raises(P.ProbeRefused):
            P.responder_argv(7391, "/a/T.zip", 1, teams="a,b,c,d,e", spec=x)


# ------------------------------------------------------------------------------------- the banked cells, REAL
def test_the_seven_target_chain_is_the_eighteen_real_cells_x76s_own_probe_banked():
    """The REAL records (no stand-in): under the fallback the banked cells are exactly the eighteen X76's probe
    spec verifies in this checkout (six targets), from the same X74 and X72 verdicts of record."""
    b, b76 = P.banked(spec=sp(7)), P.banked(spec=CLI76.x76_probe_spec())
    assert sorted(b["cells"]) == sorted(SEVEN[:6]) and b["cells"] == b76["cells"] and b["by_team"] == b76["by_team"]
    assert sum(len(c) for c in b["cells"].values()) == 18 and b["chunks"] == b76["chunks"] == P.banked()["chunks"]
    assert b["upstream"] == b76["upstream"] and b["upstream"]["target"] == "end" and b["play_commit"] == COMMIT
    assert b["upstream"]["upstream"]["target"] == "plat" and b["upstream"]["sha256"] == CLI76.X74_VERDICT_SHA256


def test_x74s_x72s_or_x71s_link_that_no_longer_verifies_is_a_refusal_under_the_fallback_too(
        record, monkeypatch):  # noqa: F811
    assert P.banked(record, spec=sp(7))["cells"] == P.banked(spec=sp(7))["cells"]
    rel = "read/ledger/swap__r7112.json"
    chunk = json.loads((record / rel).read_text())
    chunk["counts"][sorted(chunk["counts"])[0]]["wins"] += 1
    (record / rel).write_text(json.dumps(chunk, sort_keys=True) + "\n")
    with pytest.raises(P.ProbeRefused, match="swap__r7112.json: no longer matches X71's SHA256SUMS"):
        P.banked(record, spec=sp(7))
    with monkeypatch.context() as m:
        m.setattr(CLI74, "X72_VERDICT_SHA256", "0" * 64)
        with pytest.raises(P.ProbeRefused, match="no longer the verdict X74's tool names .* X72's banked record "
                                                 "changed") as exc:
            P.banked(spec=sp(7))
        assert exc.value.code == 3
    monkeypatch.setattr(CLI76, "X74_VERDICT_SHA256", "0" * 64)
    with pytest.raises(P.ProbeRefused, match="no longer the verdict X77's tool names .* X74's banked record "
                                             "changed") as exc:
        P.banked(spec=sp(7))
    assert exc.value.code == 3


# ------------------------------------------------------------------------------------------------ the statistic
def _random_cells(rng: random.Random, targets):
    out = {}
    for t in targets:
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


def test_classify_is_the_frozen_classify_asked_about_eight_and_about_seven_targets(asked, rule):
    rng = random.Random(7700 + asked.n)
    seen = set()
    for _ in range(600):
        cells = _random_cells(rng, asked.targets)
        mine, frozen = classify(cells, asked.n), asked.R.classify(cells, 3)
        assert {k: v for k, v in frozen.items() if k not in ("schema", "read")} == mine
        seen.add((mine["cls"]["end3"], mine["why"].split(":")[0][:11]))
    assert {c for c, _ in seen} == CLASSES <= set(rule["PROBE_CLASSES"])
    assert ("INCONCLUSIVE", "the control") in seen and asked.R.mult(asked.n) == P.mult(asked.n)


@pytest.mark.parametrize("edit, cls", [
    ({}, "NOT-MORE-BY-BAR"),
    ({"end3": (0.165, 0.165)}, "MORE-EXPLOITABLE"),
    ({"end3": (-0.035, -0.035)}, "LESS-EXPLOITABLE"),
    ({"end3": (0.090, 0.090)}, "UNRESOLVED"),
    ({"end3": (0.285, 0.045)}, "UNRESOLVED"),              # +10 pp with a 24 pp split: the spread widens it
    ({"c0": (-0.025, -0.025), "end3": (0.165, 0.165)}, "INCONCLUSIVE"),     # the control did not respond
    ({"end": (0.165, 0.165)}, "NOT-MORE-BY-BAR"),          # X74's target's gap is not the arm's
    ({"plat": (0.165, 0.165)}, "NOT-MORE-BY-BAR"),         # nor X72's
])
def test_the_classes_at_eight_and_at_seven_targets(asked, edit, cls):
    cells = cells_of(dict(asked.base, **edit))
    assert classify(cells, asked.n)["cls"] == {"end3": cls} == asked.R.classify(cells, 3)["cls"]


def test_x76s_target_moves_the_interval_only_through_the_pooled_spread_and_only_when_it_is_pooled():
    """A 16 pp split between X76's ``end2`` responders widens the arm's interval under EIGHT; under SEVEN the same
    cells are not read at all."""
    split = {"end2": (0.145, -0.015)}
    eight = classify(cells_of(dict({t: (0.065, 0.065) for t in EIGHT}, **split)), 8)
    flat = classify(cells_of({t: (0.065, 0.065) for t in EIGHT}), 8)
    assert eight["s2r"] > 0 == flat["s2r"] and eight["arms"]["end3"]["se"] > flat["arms"]["end3"]["se"]
    seven = classify(cells_of(dict({t: (0.065, 0.065) for t in EIGHT}, **split)), 7)
    assert seven == classify(cells_of({t: (0.065, 0.065) for t in SEVEN}), 7) and "end2" not in seven["targets"]


def test_a_missing_cell_of_any_pooled_target_is_inconclusive(asked):
    for tag in asked.targets:
        for cell in P.CELLS:
            cells = cells_of(asked.base)
            del cells[tag][cell]
            got = classify(cells, asked.n)
            assert got["cls"] == {"end3": "INCONCLUSIVE"} and f"{tag}/{cell}: missing" in got["why"]
            assert "arms" not in got and P.reported(got, spec=sp(asked.n)) is None
            assert P.reported(got, spec=sp(asked.n), against="plat") is None


def test_an_end_within_rule_8_of_a_boundary_satisfies_neither_side(asked):
    hit = {}
    for wins in range(round(0.52 * P.G), round(0.66 * P.G)):
        cells = cells_of(asked.base)
        cells["end3"]["r7111"]["wins"] = cells["end3"]["r7112"]["wins"] = wins
        got = classify(cells, asked.n)
        assert got["near_boundary"] == asked.R.classify(cells, 3)["near_boundary"]
        a = got["arms"]["end3"]
        for note in got["near_boundary"]:
            if "upper end" in note and note.endswith("+0.05"):
                assert abs(a["hi"] - P.BAR) <= P.RULE8 and got["cls"]["end3"] == "UNRESOLVED"
                hit["bar"] = True
            if "lower end" in note:
                assert abs(a["lo"]) <= P.RULE8 and got["cls"]["end3"] == "UNRESOLVED"
                hit["zero"] = True
        if not got["near_boundary"]:
            want = ("MORE-EXPLOITABLE" if a["lo"] > 0 else "LESS-EXPLOITABLE" if a["hi"] < 0
                    else "NOT-MORE-BY-BAR" if a["hi"] < P.BAR else "UNRESOLVED")
            assert got["cls"]["end3"] == want
    assert hit == {"bar": True, "zero": True}


def test_the_interval_pools_the_chosen_targets_and_the_differences_are_reported_without_a_class(asked):
    n, x = asked.n, sp(asked.n)
    cells = cells_of(dict(asked.base, end3=(0.115, 0.115), end=(0.085, 0.085), end2=(0.095, 0.095)))
    got = classify(cells, n)
    p0, pc, pa, pe, pe2 = 0.475, 0.565, 0.615, 0.585, 0.595
    v0 = p0 * (1 - p0) / P.G0

    def var(p):
        return p * (1 - p) / P.G / 2 + v0

    m, se = P.mult(n), (var(pa) + var(pc)) ** 0.5
    a = got["arms"]["end3"]
    assert got["s2r"] == 0.0 and got["mult"] == m and sorted(got["targets"]) == sorted(asked.targets)
    assert round(m, 3) == {8: 2.306, 7: 2.365}[n]
    assert (round(a["D"], 12), round(a["se"], 12)) == (0.05, round(se, 12))
    assert (round(a["lo"], 12), round(a["hi"], 12)) == (round(0.05 - m * se, 12), round(0.05 + m * se, 12))
    # L(end3) - L(end): reported under BOTH poolings, with the pooling's own multiplier
    r = P.reported(got, spec=x)
    se_r = (var(pa) + var(pe)) ** 0.5
    assert r["what"] == "L(end3) - L(end): reported, NO class" and set(r) == {"what", "D", "se", "lo", "hi"}
    assert (round(r["D"], 12), round(r["se"], 12)) == (0.03, round(se_r, 12))
    assert (round(r["lo"], 12), round(r["hi"], 12)) == (round(0.03 - m * se_r, 12), round(0.03 + m * se_r, 12))
    # L(end3) - L(end2): reported only when X76's cells are pooled
    assert x.also_reported == (("end2",) if n == 8 else ())
    if n == 8:
        r2 = P.reported(got, spec=x, against="end2")
        se2 = (var(pa) + var(pe2)) ** 0.5
        assert r2["what"] == "L(end3) - L(end2): reported, NO class"
        assert (round(r2["D"], 12), round(r2["se"], 12)) == (0.02, round(se2, 12))
        assert (round(r2["lo"], 12), round(r2["hi"], 12)) == (round(0.02 - m * se2, 12), round(0.02 + m * se2, 12))
    # the responder spread is pooled over the chosen targets: an earlier target's split widens the arm's interval
    for other in asked.targets[4:-1]:
        split = classify(cells_of(dict(asked.base, end3=(0.115, 0.115), **{other: (0.145, -0.015)})), n)
        e = [split["targets"][t]["e"] for t in asked.targets]
        assert split["s2r"] == max(0.0, sum(e) / n) / 2.0 > 0 and split["arms"]["end3"]["se"] > a["se"]


def test_the_real_eighteen_banked_cells_pool_with_the_new_target_over_seven_and_with_a_stand_in_end2_over_eight():
    b = P.banked(spec=sp(7))
    new = cells_of({"end3": (0.07, 0.07), "end2": (0.06, 0.08)}, g0=0.02)
    for n in (7, 8):
        got = classify(dict(b["cells"], **new), n)
        e = [got["targets"][t]["e"] for t in TARGETS[n]]
        assert got["s2r"] == max(0.0, sum(e) / n) / 2.0 and got["mult"] == P.mult(n)
        assert round(100 * got["control_L"], 2) == 5.66 and got["cls"]["end3"] != "INCONCLUSIVE"
        six = P.classify(b["cells"], SEVEN[:6], ("end",))        # X74's own read of the same eighteen: six targets
        assert {t: got["targets"][t] for t in SEVEN[:6]} == six["targets"] and six["mult"] == P.mult(6)


# ------------------------------------------------------------------------------------- the synthetic world
def make_x77_run(models: Path, seed: int, k: int) -> Path:
    """Lineage ``seed``'s run dir as the trainer leaves it after X77's round ``k`` (PREREG §3): round 1 is a FORK
    of X76's round-8 final into ``rb_x77_swapdose_s739N`` (``--seed`` and ``--run-name`` typed), rounds 2..8 RESTART
    the same run from its own ``final_model.zip``; every launch types ``--trunk-precision fp32``."""
    run = S.RUN_FMT.format(seed=seed)
    prun, psha = S.PARENTS[seed]
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x77 final {seed} r{k}".encode())
    (d / "final_model.magnet.pt").write_bytes(f"x77 magnet {seed} r{k}".encode())
    step = F.target(k, spec=S.x77_spec()) + OVER
    fork_model = str(models / prun / "final_model.zip")
    cli = {"ent_coef": 0.0, "seed": seed, "run_name": run if k == 1 else None,
           "model": fork_model if k == 1 else str(d / "final_model.zip"), "steps": F.target(k, spec=S.x77_spec()),
           "trunk_precision": "fp32"}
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


def _responder(models: Path, seed: int, t: F.Final, spec: P.ProbeSpec) -> Path:
    d = models / spec.run_name(seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"{spec.target_tag} responder {seed}".encode())
    md = {"num_timesteps": t.step + P.L_RESP + 19_000, "ent_coef": 0.05, "magnet_kl_coef": 0.0,
          "cli_args": {"seed": seed}, "pin_history": [{"git_hash": P.PIN}],
          "lineage": {"role": "exploiter", "fork_parent": {"sha256": t.sha256}}}
    (d / "metadata.json").write_text(json.dumps(md))
    rec = {"target_file": t.path, "fork_step": t.step, "archetype": "offense", "teams": team_paths()}
    (d / "exploiter_record.json").write_text(json.dumps(rec))
    return d


def git(repo: Path, *args: str, when: str = WHEN) -> str:
    env = dict({k: v for k, v in os.environ.items() if not k.startswith("GIT_")}, GIT_COMMITTER_DATE=when,
               GIT_AUTHOR_DATE=when)
    return subprocess.run(["git", "-C", str(repo), *GIT, *args], check=True, capture_output=True, text=True,
                          env=env).stdout


@pytest.fixture()
def probe_world(x76_world, monkeypatch, tmp_path):  # noqa: F811
    """X76's round 8 archived by X76's own step and X77's registered parents patched to those copies; X77's rounds
    3, 4 and 5 archived, lineage 1's round-4 copy the target, its two ``end3`` responders finished. X76's own probe
    READ at its round 8 by X76's tool on stand-in ``end2`` responders (``w.x76``: its verdict's text, pooled over
    the REAL eighteen banked cells; driven once a process, its paths are the first world's). A scratch git
    repository on ``main`` (``w.repo``) holding X76's slots file; ``w.commit()`` commits a verdict under X76's
    measurement directory there. ``w.drive`` is X77's driver on it."""
    models, _x76_root = x76_world
    train_x76_round(models, 8)
    r8 = F.archive(8, models_dir=models, spec=S76.x76_spec())
    assert [f.step for f in r8] == [X76_R8_STEP] * 3
    monkeypatch.setattr(S, "PARENTS", {seed: (S.PARENTS[seed][0], f.sha256) for seed, f in zip(S.SEEDS, r8)})
    root = tmp_path / "archive" / "x77_swap_dose" / "finals"
    for k in (3, 4, 5):
        for s in S.SEEDS:
            make_x77_run(models, s, k)
        F.archive(k, models_dir=models, spec=S.x77_spec())
    monkeypatch.setattr(E, "read_exploiter", _read_exploiter)
    real = E.load_teamsets   # the committed teamsets file exists in THIS checkout only, not in the stand-in play dir
    monkeypatch.setattr(E, "load_teamsets", lambda path=None: real(path) if Path.cwd() == repo_path() else {})
    kw = dict(archive_root=root, models_dir=models)
    t = P.target_final(4, spec=CLI.x77_probe_spec(), **kw)
    x76 = CLI76.x76_probe_spec()
    t76 = P.target_final(8, models_dir=models, spec=x76)
    for s in P.SEEDS:
        _responder(models, s, t, CLI.x77_probe_spec())
        _responder(models, s, t76, x76)
    play = tmp_path / "play"
    (play / "src").mkdir(parents=True)
    if t76.sha256 not in _X76_READ:
        assert P.drive(8, play, tmp_path / "x76_work", models_dir=models, run=_Runner(), py="PY", cpus="5-7",
                       spec=x76) == 0
        _X76_READ[t76.sha256] = (tmp_path / "x76_work" / "x76_probe_verdict.json").read_text()
    x76_text = _X76_READ[t76.sha256]

    repo = tmp_path / "repo"
    (repo / CLI.X76_DIR).mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / CLI.X76_SLOTS).write_text(json.dumps({"read_round": 8, "slots": {"end_s7381": t76.sha256}}))
    (repo / CLI.X76_DIR / "read_spec_kakuna.json").write_text(json.dumps({"schema": "a read spec"}))
    (repo / CLI.X76_DIR / "notes.json").write_text("not JSON")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "X76's registration", when="2026-12-12T00:00:00+00:00")
    monkeypatch.setattr(CLI, "X76_SLOTS_SHA256", sha256_file(repo / CLI.X76_SLOTS))
    # the EIGHT spec reads X76's verdict in the checkout's working tree: here, the scratch repository's
    real_up = P.upstream_cells

    def in_the_scratch_repo(spec, b, verdict_file=None):
        if verdict_file is None and spec.name == "X77" and spec.upstream().name == "X76":
            verdict_file = repo / spec.upstream_verdict[0]
        return real_up(spec, b, verdict_file)

    monkeypatch.setattr(P, "upstream_cells", in_the_scratch_repo)

    def commit(text=x76_text, rel=VERDICT, edit=None, when=WHEN):
        if edit is not None:
            doc = json.loads(text)
            edit(doc)
            text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "X76's probe verdict", when=when)
        return git(repo, "rev-parse", "HEAD").strip()

    def drive(run, work="work", k=4, **more):
        return CLI.drive(k, play, tmp_path / work, run=run, py="PY", cpus="5-7", repo=repo, **kw, **more)

    return SimpleNamespace(models=models, root=root, t=t, t76=t76, play=play, work=tmp_path / "work", tmp=tmp_path,
                           repo=repo, x76=x76_text, commit=commit, drive=drive, kw=kw,
                           pooling=lambda **more: CLI.pooling(repo=repo, **more),
                           head=lambda: git(repo, "rev-parse", "HEAD").strip())


def test_the_synthetic_world_is_x77s_registered_shape_and_x76s_probe_read_its_round_eight(probe_world, rule):
    w = probe_world
    r0 = F.load_round(0, models_dir=w.models, spec=S.x77_spec())
    assert [(f.round, f.run, f.sha256, f.step) for f in r0] == [
        (0, S.PARENTS[s][0], S.PARENTS[s][1], X76_R8_STEP) for s in S.SEEDS]
    assert r0[0].path == w.t76.path and r0[0].sha256 == w.t76.sha256            # X76's probe's target IS round 0
    assert w.t.source == "archive" and w.t.path == str(w.root / "r4" / "rb_x77_swapdose_s7391" / "final_model.zip")
    assert 700_000_170 <= w.t.step < 720_000_170 and F.target(8, spec=S.x77_spec()) == 780_000_170
    doc = json.loads(w.x76)
    assert (doc["schema"], doc["round"], doc["plan"]["tag"], doc["plan"]["target_sha256"]) == (
        "x76_probe_verdict_v1", 8, "end2", w.t76.sha256)
    assert sorted(doc["cells"]) == sorted(EIGHT[:7]) and doc["cls"] == {"end2": "NOT-MORE-BY-BAR"}
    assert "pooling" not in doc and "reported_also" not in doc and "pooling" not in doc["plan"]   # X76's own shape
    # the frozen rule's launch condition identifies this document as X76's probe of its read final
    assert rule["probe_class"](doc, rule["X76_PROBE"], 8, w.t76.sha256) == ("NOT-MORE-BY-BAR", [])


# ------------------------------------------------------------------------------------- §10's rule: the discovery
def test_with_no_x76_probe_verdict_committed_the_rule_reads_seven_targets(probe_world):
    w = probe_world
    got = w.pooling(now="2026-12-20T00:00:00Z")
    assert got == {"rule": "PREREG §10", "targets": 7, "x76_cells": "not pooled", "multiplier": P.mult(7),
                   "reason": f"no X76 probe verdict is committed under {CLI.X76_DIR}/ on main ({w.head()[:9]})",
                   "x76_verdict": None, "main": w.head(), "evaluated_at": "2026-12-20T00:00:00Z"}
    assert CLI.x77_probe_spec(got).targets == SEVEN
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", w.pooling()["evaluated_at"])
    assert CLI.committed_x76_verdicts(w.repo) == (w.head(), [])


def test_a_verdict_only_in_the_working_tree_or_only_on_another_branch_is_not_committed_on_main(probe_world):
    w = probe_world
    (w.repo / VERDICT).parent.mkdir(parents=True)
    (w.repo / VERDICT).write_text(w.x76)                              # written, never committed
    assert w.pooling()["targets"] == 7 and w.pooling()["x76_verdict"] is None
    git(w.repo, "add", "-A")                                          # staged is not committed either
    assert w.pooling()["reason"].startswith("no X76 probe verdict is committed")
    git(w.repo, "checkout", "-q", "-b", "side")
    git(w.repo, "commit", "-q", "-m", "on a branch")
    assert w.pooling()["targets"] == 7                                # committed, but not on main
    git(w.repo, "checkout", "-q", "main")
    assert w.pooling()["targets"] == 7 and not (w.repo / VERDICT).exists()
    git(w.repo, "merge", "-q", "--ff-only", "side")
    assert w.pooling()["targets"] == 8                                # on main: now it is the verdict of record


def test_one_good_committed_verdict_pools_x76s_cells_over_eight_targets(probe_world):
    w = probe_world
    commit = w.commit()
    got = w.pooling(now="2026-12-20T00:00:00Z")
    sha = sha256_file(w.repo / VERDICT)
    assert got == {"rule": "PREREG §10", "targets": 8, "x76_cells": "pooled", "multiplier": P.mult(8),
                   "reason": f"X76's probe verdict of record is committed, {VERDICT} (sha256 {sha[:12]}, commit "
                             f"{commit[:9]} of {WHEN}); its class is not INCONCLUSIVE; it verifies as the same game "
                             f"as the eighteen banked cells",
                   "x76_verdict": {"path": VERDICT, "sha256": sha, "commit": commit, "committed": WHEN},
                   "main": commit, "evaluated_at": "2026-12-20T00:00:00Z"}
    assert "NOT-MORE-BY-BAR" not in json.dumps(got)                   # the reason never quotes X76's class
    x = CLI.x77_probe_spec(got)
    assert x.targets == EIGHT and x.upstream_verdict == (VERDICT, sha) and x.also_reported == ("end2",)
    # its cells are then the chain's last link: the eighteen real ones and X76's three, as its verdict classed them
    b = P.banked(spec=x)
    doc = json.loads(w.x76)
    assert sorted(b["cells"]) == sorted(EIGHT[:7]) and b["cells"] == doc["cells"] and b["by_team"] == doc["by_team"]
    assert b["upstream"] == {"verdict": VERDICT, "sha256": sha, "target": "end2", "round": 8,
                             "target_sha256": w.t76.sha256,
                             "upstream": P.banked(spec=CLI76.x76_probe_spec())["upstream"]}
    # a later commit that does not touch the file leaves the record's commit and date as they were
    (w.repo / "README").write_text("later")
    git(w.repo, "add", "-A")
    git(w.repo, "commit", "-q", "-m", "later", when="2026-12-25T00:00:00+00:00")
    later = w.pooling()
    assert later["x76_verdict"] == got["x76_verdict"] and later["main"] == w.head() != commit


def _bump(doc, tag, cell="k0"):
    doc["cells"][tag][cell]["wins"] += 1


NOT_ITS = "it is not X76's probe of X76's round-8 final of lineage 7381: its "
NOT_SAME = "it is not the same game as the eighteen banked cells: "


@pytest.mark.parametrize("edit, failed, identity", [
    (lambda d: d["cls"].update(end2="INCONCLUSIVE"),
     ["its class of 'end2' is 'INCONCLUSIVE', not one of MORE-EXPLOITABLE, LESS-EXPLOITABLE, NOT-MORE-BY-BAR, "
      "UNRESOLVED"], False),                # the frozen rule reads INCONCLUSIVE as a class; §10 does not pool it
    (lambda d: d.pop("cls"),
     ["its class of 'end2' is None, not one of MORE-EXPLOITABLE, LESS-EXPLOITABLE, NOT-MORE-BY-BAR, UNRESOLVED"], True),
    (lambda d: (d.update(round=4), d["plan"].update(round=4)),                       # another round's final
     [NOT_ITS + "round is 4, not 8", NOT_ITS + "planned round is 4, not 8"], True),
    (lambda d: d.update(round=True), [NOT_ITS + "round is True, not 8"], True),
    (lambda d: d["plan"].update(target_sha256="0" * 64),
     [NOT_ITS + "target's sha256 is '" + "0" * 64 + "', not "], True),
    (lambda d: d.update(prereg=S.PREREG), [NOT_ITS + f"prereg is '{S.PREREG}', not '{S76.PREREG}'",
                                           NOT_SAME + "its schema and registration"], True),
    (lambda d: _bump(d, "plat"),                                                     # other pooled cells
     [NOT_SAME + "the earlier probes' cells in it, and the verdict it read them from"], False),
    (lambda d: _bump(d, "swap", "r7111"), [NOT_SAME + "X71's twelve cells in it"], False),
    (lambda d: d["banked"]["upstream"].update(sha256="0" * 64),                      # pooled from another X74 verdict
     [NOT_SAME + "the earlier probes' cells in it, and the verdict it read them from"], False),
    (lambda d: (d["banked"].update(play_commit="0" * 40), d["plan"].update(play_commit="0" * 40)),
     [NOT_SAME + "X71's chunks and play commit"], False),                            # another play commit
    (lambda d: d.update(transport="showdown"), [NOT_SAME + "its transport, regime and games"], False),
    (lambda d: _bump(d, "end2"), [NOT_SAME + "its by-team sums"], False),
    (lambda d: d["plan"].update(team_paths=[]), [NOT_SAME + "its team files"], False),
    (lambda d: d.update(cells="no cells"),
     [NOT_SAME + "it is not a probe verdict's document (AttributeError: "], False),
    (lambda d: d.update(by_team={"end2": {"k0": {"a": 1}}}),
     [NOT_SAME + "it is not a probe verdict's document (TypeError: "], False),
    (lambda d: (d["cls"].update(end2="INCONCLUSIVE"), d.update(round=5), _bump(d, "end")),   # every failure is named
     [NOT_ITS + "round is 5, not 8", "its class of 'end2' is 'INCONCLUSIVE', not one of MORE-EXPLOITABLE, "
      "LESS-EXPLOITABLE, NOT-MORE-BY-BAR, UNRESOLVED",
      NOT_SAME + "the earlier probes' cells in it, and the verdict it read them from"], True),
])
def test_a_committed_verdict_that_fails_a_check_is_not_pooled_and_every_failed_check_is_recorded(
        probe_world, rule, edit, failed, identity):
    """§10's "otherwise": a failure of X76's link is SEVEN targets with the reason recorded, never a refusal."""
    w = probe_world
    commit = w.commit(edit=edit)
    got = w.pooling()
    sha = sha256_file(w.repo / VERDICT)
    head = f"X76's probe verdict {VERDICT} (sha256 {sha[:12]}, commit {commit[:9]} of {WHEN}) is committed and is " \
           f"not pooled: "
    assert (got["targets"], got["x76_cells"], got["multiplier"]) == (7, "not pooled", P.mult(7))
    assert got["reason"].startswith(head)
    named = got["reason"][len(head):].split("; ")
    assert len(named) == len(failed) and all(n.startswith(f) for n, f in zip(named, failed)), named
    assert got["x76_verdict"] == {"path": VERDICT, "sha256": sha, "commit": commit, "committed": WHEN}
    assert CLI.x77_probe_spec(got).targets == SEVEN
    # the frozen rule's own identity check of X76's probe agrees on which documents are X76's probe of its final
    doc = json.loads((w.repo / VERDICT).read_text())
    cls, probs = rule["probe_class"](doc, rule["X76_PROBE"], 8, w.t76.sha256)
    assert (cls is None) == bool(probs) == identity


@pytest.mark.parametrize("edit", [
    lambda d: d["plan"].update(rehearsal=True),                      # a rehearsal is no verdict
    lambda d: d["plan"].pop("rehearsal"),
    lambda d: d.update(schema="x76_probe_rehearsal_v1"),
    lambda d: d.update(schema="x74_probe_verdict_v1"),               # another registration's
    lambda d: d.pop("plan"),
])
def test_a_committed_file_that_is_not_an_x76_probe_verdict_by_its_own_words_is_no_candidate(probe_world, edit):
    w = probe_world
    w.commit(edit=edit)
    got = w.pooling()
    assert got["targets"] == 7 and got["x76_verdict"] is None
    assert got["reason"] == f"no X76 probe verdict is committed under {CLI.X76_DIR}/ on main ({w.head()[:9]})"
    w.commit(rel=f"{CLI.X76_DIR}/record/probe_verdict.txt")          # not a .json; and outside the directory
    w.commit(rel="designs/elsewhere/probe_verdict.json")
    assert w.pooling()["targets"] == 7


def test_a_working_copy_that_is_not_the_committed_bytes_is_refused_as_a_dirty_record(probe_world, capsys, monkeypatch):
    w = probe_world
    w.commit()
    (w.repo / VERDICT).write_text(w.x76.replace('"round": 8', '"round": 4'))
    with pytest.raises(P.ProbeRefused, match="does not hold the bytes committed on main .*a dirty record") as exc:
        w.pooling()
    assert exc.value.code == 3
    (w.repo / VERDICT).unlink()                                       # missing is not "no verdict": it IS committed
    with pytest.raises(P.ProbeRefused, match="a dirty record"):
        w.pooling()
    assert w.drive(_Runner()) == 3 and not w.work.exists()
    assert "[x77 probe] REFUSED (exit 3): " in capsys.readouterr().out
    monkeypatch.setattr(CLI, "repo_path", lambda *parts: w.repo.joinpath(*parts))
    assert CLI.main(["pooling"]) == 3 and "a dirty record" in capsys.readouterr().err
    (w.repo / VERDICT).write_text(w.x76)
    assert w.pooling()["targets"] == 8


def test_two_different_committed_verdicts_are_a_refusal_never_a_pick_and_copies_are_one_verdict(probe_world):
    w = probe_world
    w.commit()
    other = f"{CLI.X76_DIR}/probe_r8/x76_probe_verdict.json"
    w.commit(rel=other)                                               # the same bytes at a second path: one verdict
    got = w.pooling()
    sha = sha256_file(w.repo / VERDICT)
    assert got["targets"] == 8 and got["x76_verdict"]["path"] == other < VERDICT
    assert got["x76_verdict"]["also_at"] == [VERDICT] and got["x76_verdict"]["sha256"] == sha
    (w.repo / VERDICT).write_text("dirty")                            # every copy must be clean
    with pytest.raises(P.ProbeRefused, match="record/probe_verdict.json: .*a dirty record"):
        w.pooling()
    w.commit(edit=lambda d: _bump(d, "end2"))                         # now the two paths differ
    with pytest.raises(P.ProbeRefused,
                       match="2 different X76 probe verdicts are committed .*never picks: a HOLD") as exc:
        w.pooling()
    assert exc.value.code == 3 and other in str(exc.value) and VERDICT in str(exc.value)
    assert w.drive(_Runner()) == 3 and not w.work.exists()


def test_x74s_link_broken_is_a_refusal_whether_or_not_a_verdict_is_committed(probe_world, monkeypatch):
    """Only X76's link is ever dropped: the banked chain under it refuses under both poolings (exit 3)."""
    w = probe_world
    assert w.drive(_Runner(rc={"r7112": 1}), work="planned") == 4     # a work dir whose plan froze SEVEN
    monkeypatch.setattr(CLI76, "X74_VERDICT_SHA256", "0" * 64)
    why = "no longer the verdict X76's tool names .* X74's banked record changed"
    for work in ("seven", "eight"):                                   # no verdict committed, then one
        if work == "eight":
            w.commit()
        with pytest.raises(P.ProbeRefused, match=why) as exc:
            w.pooling()                                               # the rule is read over a chain that verifies
        assert exc.value.code == 3 and w.drive(_Runner(), work=work) == 3 and not (w.tmp / work).exists()
    assert w.drive(_Runner(), work="planned") == 3                    # the recorded choice does not save it either
    assert "no longer the verdict X77's tool names" in (w.tmp / "planned" / "run.log").read_text()
    assert not (w.tmp / "planned" / "x77_probe_verdict.json").exists()


def test_x72s_link_or_x71s_record_broken_is_a_refusal_with_a_verdict_committed(
        probe_world, record, monkeypatch):  # noqa: F811
    w = probe_world
    w.commit()
    rel = "read/ledger/c0__k0.json"
    chunk = json.loads((record / rel).read_text())
    chunk["counts"][sorted(chunk["counts"])[0]]["wins"] += 1
    (record / rel).write_text(json.dumps(chunk, sort_keys=True) + "\n")
    with pytest.raises(P.ProbeRefused, match="c0__k0.json: no longer matches X71's SHA256SUMS"):
        w.pooling(record=record)
    assert w.drive(_Runner(), record=record) == 3
    monkeypatch.setattr(CLI74, "X72_VERDICT_SHA256", "0" * 64)
    with pytest.raises(P.ProbeRefused, match="no longer the verdict X74's tool names"):
        w.pooling()


def test_a_moved_x76_slots_file_or_a_repository_without_main_is_a_refusal(probe_world, monkeypatch, tmp_path):
    w = probe_world
    monkeypatch.setattr(CLI, "X76_SLOTS_SHA256", "0" * 64)
    assert w.pooling()["targets"] == 7                                # no candidate: the slots file is not read
    w.commit()
    with pytest.raises(P.ProbeRefused, match="slots_K8.json is not X76's committed slots file .*frozen record changed"):
        w.pooling()
    bare = tmp_path / "no_main"
    bare.mkdir()
    git(bare, "init", "-q", "-b", "trunk")
    for repo in (bare, tmp_path / "nowhere"):
        with pytest.raises(P.ProbeRefused, match="has no local main branch") as exc:
            CLI.pooling(repo=repo)
        assert exc.value.code == 3


# ------------------------------------------------------------------------------------- the plan and the driver
def test_the_plan_names_x77s_archive_copy_the_two_end3_responders_and_the_pooling_read_now(probe_world):
    w, t = probe_world, probe_world.t
    p = CLI.plan(4, repo=w.repo, **w.kw)
    assert (p["schema"], p["tag"], p["round"], p["target"], p["target_step"], p["target_sha256"], p["target_run"]) == (
        "x77_probe_plan_v1", "end3", 4, t.path, t.step, t.sha256, "rb_x77_swapdose_s7391")
    assert p["cells"]["k0"] == {"path": t.path, "sha256": t.sha256, "games_per_team": 1600}
    for s in P.SEEDS:
        f = w.models / f"rb_x35_x71_end3_s{s}" / "final_model.zip"
        assert p["cells"][f"r{s}"] == {"path": str(f), "sha256": sha256_file(f), "games_per_team": 800}
    assert p["play_commit"] == COMMIT and p["rehearsal"] is False
    assert (p["pooling"]["targets"], p["pooling"]["x76_cells"], p["pooling"]["x76_verdict"]) == (7, "not pooled", None)
    x = CLI.x77_probe_spec(p["pooling"])
    assert sum(P.want(p, c, spec=x)["games_per_team"] * 5 for c in P.CELLS) == 16_000
    want = P.want(p, "k0", spec=x)
    assert (want["schema"], want["target_tag"], want["seed"], want["regime"]) == (
        "x77_probe_chunk_v1", "end3", 20261020, "greedy-vs-greedy")
    commit = w.commit()
    p8 = CLI.plan(4, repo=w.repo, **w.kw)
    assert p8["pooling"]["targets"] == 8 and p8["pooling"]["x76_verdict"]["commit"] == commit
    assert {k: v for k, v in p8.items() if k != "pooling"} == {k: v for k, v in p.items() if k != "pooling"}
    # X76's probe finds no target of its own under X77's archive, and a responder's record is still judged
    with pytest.raises(P.ProbeRefused, match="rb_x76_swapdose_s7381 r4: no finals.json"):
        P.plan(4, spec=CLI76.x76_probe_spec(), **w.kw)
    md = w.models / "rb_x35_x71_end3_s7112" / "metadata.json"
    md.write_text(json.dumps(dict(json.loads(md.read_text()), magnet_kl_coef=0.05)))
    with pytest.raises(P.ProbeRefused, match="rb_x35_x71_end3_s7112: .*magnet_kl_coef 0.05"):
        CLI.plan(4, repo=w.repo, **w.kw)


def test_a_read_round_below_4_or_past_8_has_no_probe_and_an_odd_read_round_has_one(probe_world, capsys, monkeypatch):
    """PREREG §10 / §16 step 7: no probe below read round 4. Round 3 IS archived here: the refusal is the round's,
    never a missing file's, and it comes before the repository is read (two verdicts are committed: a HOLD)."""
    w = probe_world
    w.commit()
    w.commit(rel=f"{CLI.X76_DIR}/other.json", edit=lambda d: _bump(d, "end2"))
    assert F.load_final(3, 7391, root=w.root, models_dir=w.models, spec=S.x77_spec()).round == 3
    monkeypatch.setattr(CLI, "repo_path", lambda *parts: w.repo.joinpath(*parts))
    common = ["--archive-root", str(w.root), "--models-dir", str(w.models)]
    for k in (0, 1, 2, 3, 9):
        why = f"round {k} is not one of 4..8 .*when the read round is below 4 no probe is played"
        for call in (lambda: CLI.plan(k, repo=w.repo, **w.kw),
                     lambda: P.card(k, py="PY", spec=CLI.x77_probe_spec(), **w.kw),
                     lambda: P.target_final(k, spec=CLI.x77_probe_spec(), **w.kw),
                     lambda: CLI.spec_for(k, w.work, repo=w.repo)):
            with pytest.raises(P.ProbeRefused, match=why):
                call()
        assert w.drive(_Runner(), work=f"low{k}", k=k) == 3 and not (w.tmp / f"low{k}").exists()
        assert re.search(why, capsys.readouterr().out)
        for cmd in (["argv", "--seed", "7111"], ["card"], ["plan"],
                    ["drive", "--play-dir", str(w.play), "--work-dir", str(w.tmp / f"cli{k}")]):
            assert CLI.main([cmd[0], "--round", str(k), *cmd[1:], *common]) == 3
            assert re.search(why, capsys.readouterr().err)
    for bad in (True, "4", 4.0):
        with pytest.raises(P.ProbeRefused):
            CLI.spec_for(bad, repo=w.repo)
    t5 = P.target_final(5, spec=CLI.x77_probe_spec(), **w.kw)
    assert t5.round == 5 and t5.path == str(w.root / "r5" / "rb_x77_swapdose_s7391" / "final_model.zip")
    assert 720_000_170 <= t5.step < 740_000_170
    with pytest.raises(P.ProbeRefused, match="rb_x77_swapdose_s7391 r6: no finals.json"):
        P.target_final(6, spec=CLI.x77_probe_spec(), **w.kw)
    with pytest.raises(P.ProbeRefused, match="2 different X76 probe verdicts"):    # a real round: the rule is read
        CLI.plan(4, repo=w.repo, **w.kw)


def _check_verdict(w, rule, n, work=None):
    """The verdict a drive wrote at ``n`` targets: the shared code's shape, the rule's choice recorded in it and in
    its plan, and the frozen ``x77_rule.py`` accepting it for the read round and target, and for no other."""
    work = work or w.work
    doc = json.loads((work / "x77_probe_verdict.json").read_text())
    p = json.loads((work / "plan.json").read_text())
    x = CLI.x77_probe_spec(doc["pooling"])
    b = P.banked(spec=x)
    assert (doc["schema"], doc["round"], doc["prereg"]) == ("x77_probe_verdict_v1", 4, S.PREREG)
    assert doc["plan"] == p and doc["pooling"] == p["pooling"] and doc["pooling"]["targets"] == n == len(doc["cells"])
    assert doc["pooling"]["multiplier"] == doc["mult"] == P.mult(n) and round(doc["mult"], 3) == {8: 2.306, 7: 2.365}[n]
    assert sorted(doc["cells"]) == sorted(TARGETS[n]) and {t: doc["cells"][t] for t in TARGETS[n][:-1]} == b["cells"]
    assert sorted(doc["by_team"]) == sorted(TARGETS[n]) == sorted(doc["targets"])
    assert doc["cells"]["end3"]["k0"] == {"wins": 3800, "finished": 8000, "attempted": 8000, "ties": 0}
    assert [doc["cells"]["end3"][c]["attempted"] for c in P.CELLS] == [8000, 4000, 4000]
    again = P.classify(doc["cells"], x.targets, ("end3",))
    assert same(doc, dict(again, **{k: doc[k] for k in (
        "schema", "prereg", "round", "cells", "reported", "reported_also", "pooling", "by_team", "transport",
        "regime", "plan", "banked")}))
    assert doc["banked"] == {"record": P.X71_RECORD, "play_commit": COMMIT, "chunks": b["chunks"],
                             "upstream": b["upstream"]}
    # L(end3) - L(end) always; L(end3) - L(end2) when, and only when, X76's cells are pooled
    assert doc["reported"]["what"] == "L(end3) - L(end): reported, NO class"
    assert same(doc["reported"], P.reported(again, spec=x))
    if n == 8:
        assert list(doc["reported_also"]) == ["end2"] and doc["banked"]["upstream"]["target"] == "end2"
        assert doc["reported_also"]["end2"]["what"] == "L(end3) - L(end2): reported, NO class"
        assert same(doc["reported_also"]["end2"], P.reported(again, spec=x, against="end2"))
        assert doc["pooling"]["x76_cells"] == "pooled" and doc["banked"]["upstream"]["sha256"] == \
            doc["pooling"]["x76_verdict"]["sha256"] == sha256_file(w.repo / VERDICT)
    else:
        assert doc["reported_also"] == {} and doc["banked"]["upstream"]["target"] == "end"
        assert doc["pooling"]["x76_cells"] == "not pooled" and "end2" not in doc["cells"]
    # x77_rule.py verdict's own reading of the FILE: accepted for the read round and target, refused for another
    cls, probs = rule["probe_class"](doc, rule["PROBE"], 4, w.t.sha256)
    assert (cls, probs) == (doc["cls"]["end3"], []) and cls in rule["PROBE_CLASSES"]
    for k, sha, why in ((5, w.t.sha256, "round is 4, not 5"), (4, "0" * 64, "target's sha256"),
                        (3, w.t.sha256, "round")):
        cls, probs = rule["probe_class"](doc, rule["PROBE"], k, sha)
        assert cls is None and any(why in p for p in probs)
    assert rule["probe_class"](doc, rule["X76_PROBE"], 4, w.t.sha256)[0] is None
    return doc


def test_drive_with_no_x76_verdict_plays_the_three_cells_and_writes_the_verdict_over_seven_targets_once(
        probe_world, rule):
    w, run = probe_world, _Runner()
    assert w.drive(run) == 0 and [c for c, _a, _k in run.played] == ["k0", "r7111", "r7112"]
    for cell, argv, kw in run.played:
        out = w.work / "ledger" / f"end3__{cell}.json"
        assert argv == ["nice", "-n", "19", "taskset", "-c", "5-7", str(repo_path("scripts", "ops", "mem_cap.sh")),
                        "--name", f"x77_probe_end3__{cell}", "--max-run-s", "7200", "8", "PY", "-P",
                        str(Path(P.__file__).with_name("probe_play.py")), "--want",
                        str(w.work / "ledger" / f"want_{cell}.json"), "--out", str(out), "--checkout", str(w.play)]
        env = kw["env"]
        assert kw["cwd"] == str(w.play) and "GEN3AI_TEST_ALLOW_GPU" not in env
        assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"]) == (
            str(w.play / "src"), "", "1")
    assert sorted(f.name for f in w.work.glob("*verdict*")) == ["x77_probe_verdict.json"]
    doc = _check_verdict(w, rule, 7)
    assert doc["cls"] == {"end3": "NOT-MORE-BY-BAR"} and doc["pooling"]["x76_verdict"] is None
    assert doc["pooling"]["reason"].startswith("no X76 probe verdict is committed under ")
    log = (w.work / "run.log").read_text()
    assert "[x77 probe] pooling: 7 targets (no X76 probe verdict is committed under " in log
    assert "[x77 probe] round 4: NOT-MORE-BY-BAR" in log and "D = L(end3) - L(c0) = " in log
    assert "t(0.975, 7) = 2.365" in log and log.count("reported, no class: ") == 1
    assert "reported, no class: L(end3) - L(end) = " in log and "x76 probe" not in log
    before = (w.work / "x77_probe_verdict.json").read_bytes()
    again = _Runner(rates={"r7111": 0.9})
    assert w.drive(again) == 0 and again.played == [] and (w.work / "x77_probe_verdict.json").read_bytes() == before


def test_drive_with_x76s_verdict_committed_writes_the_verdict_over_eight_targets(probe_world, rule):
    w, run = probe_world, _Runner()
    commit = w.commit()
    assert w.drive(run) == 0 and [c for c, _a, _k in run.played] == ["k0", "r7111", "r7112"]
    doc = _check_verdict(w, rule, 8)
    assert doc["cls"] == {"end3": "NOT-MORE-BY-BAR"}
    assert doc["pooling"]["x76_verdict"] == {"path": VERDICT, "sha256": sha256_file(w.repo / VERDICT),
                                             "commit": commit, "committed": WHEN}
    assert doc["cells"]["end2"] == json.loads(w.x76)["cells"]["end2"]
    assert doc["banked"]["upstream"]["upstream"]["target"] == "end"
    log = (w.work / "run.log").read_text()
    assert "[x77 probe] pooling: 8 targets (X76's probe verdict of record is committed, " in log
    assert "t(0.975, 8) = 2.306" in log and log.count("reported, no class: ") == 2
    assert "reported, no class: L(end3) - L(end) = " in log and "reported, no class: L(end3) - L(end2) = " in log
    assert w.drive(_Runner(head="333a73ddda7829b9ccdf9e17ef04624eb40edeba"), work="held") == 5
    assert "(one playing commit for the eight targets)" in (w.tmp / "held" / "run.log").read_text()


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("rates, lost, cls, code", [
    ({"r7111": 0.60, "r7112": 0.60}, {}, "MORE-EXPLOITABLE", 0),
    ({"r7111": 0.45, "r7112": 0.45}, {}, "LESS-EXPLOITABLE", 0),
    ({"r7111": 0.557, "r7112": 0.557}, {}, "UNRESOLVED", 0),
    ({}, {"k0": 401}, "INCONCLUSIVE", 6),              # > 25 % of the target's own games did not finish
])
def test_drive_returns_the_class_the_cells_earn_under_either_pooling(probe_world, rule, committed, rates, lost, cls,
                                                                     code):
    w = probe_world
    if committed:
        w.commit()
    assert w.drive(_Runner(rates=rates, lost=lost)) == code
    doc = json.loads((w.work / "x77_probe_verdict.json").read_text())
    assert doc["cls"] == {"end3": cls} and (doc["reported"] is None) == (cls == "INCONCLUSIVE")
    assert list(doc["reported_also"]) == (["end2"] if committed else [])
    assert all((r is None) == (cls == "INCONCLUSIVE") for r in doc["reported_also"].values())
    assert doc["pooling"]["targets"] == (8 if committed else 7)
    assert rule["probe_class"](doc, rule["PROBE"], 4, w.t.sha256) == (cls, [])
    assert w.drive(_Runner()) == code                          # the banked verdict's code, nothing replayed


def test_the_plan_freezes_seven_and_a_verdict_committed_after_it_does_not_change_the_work_dir(probe_world, rule):
    w = probe_world
    first = _Runner(rc={"r7111": 1})
    assert w.drive(first) == 4 and [c for c, _a, _k in first.played] == ["k0", "r7111"]
    plan = (w.work / "plan.json").read_bytes()
    assert json.loads(plan)["pooling"]["targets"] == 7 and CLI.recorded(w.work)["targets"] == 7
    w.commit()                                                 # X76's verdict lands AFTER the plan
    assert w.pooling()["targets"] == 8                         # the rule, read now, would pool it ...
    second = _Runner()
    assert w.drive(second) == 0 and [c for c, _a, _k in second.played] == ["r7111", "r7112"]
    assert (w.work / "plan.json").read_bytes() == plan         # ... and this work dir keeps the choice of its plan
    _check_verdict(w, rule, 7)
    assert w.drive(_Runner(), work="fresh") == 0               # a NEW work dir reads the rule again
    _check_verdict(w, rule, 8, work=w.tmp / "fresh")


def test_under_an_eight_plan_a_changed_x76_verdict_is_a_refusal_and_never_a_read_on_seven(probe_world, rule):
    w = probe_world
    w.commit()
    first = _Runner(rc={"r7112": 1})
    assert w.drive(first) == 4 and json.loads((w.work / "plan.json").read_text())["pooling"]["targets"] == 8
    good = (w.repo / VERDICT).read_text()
    (w.repo / VERDICT).write_text(good.replace('"wins": 3800', '"wins": 3801'))
    assert w.drive(_Runner()) == 3                             # the working copy changed
    assert "no longer the verdict X77's tool names" in (w.work / "run.log").read_text()
    w.commit(text=(w.repo / VERDICT).read_text())              # even committed, it is not the plan's file
    assert w.drive(_Runner()) == 3 and not (w.work / "x77_probe_verdict.json").exists()
    (w.repo / VERDICT).unlink()
    assert w.drive(_Runner()) == 3 and "X76's probe verdict is missing" in (w.work / "run.log").read_text()
    w.commit(text=good)                                        # the recorded bytes again: the read finishes on eight
    last = _Runner()
    assert w.drive(last) == 0 and [c for c, _a, _k in last.played] == ["r7112"]
    _check_verdict(w, rule, 8)


def test_a_finished_work_dir_answers_with_its_verdict_whatever_the_repository_says_later(probe_world):
    w = probe_world
    assert w.drive(_Runner()) == 0
    before = (w.work / "x77_probe_verdict.json").read_bytes()
    w.commit()
    w.commit(rel=f"{CLI.X76_DIR}/other.json", edit=lambda d: _bump(d, "end2"))
    with pytest.raises(P.ProbeRefused, match="2 different X76 probe verdicts"):
        w.pooling()
    other = _Runner()
    assert w.drive(other, k=5) == 0 and other.played == []     # the verdict is written ONCE: round 4's stands
    (w.work / "plan.json").unlink()                            # the verdict itself records the choice
    assert w.drive(other) == 0 and other.played == [] and CLI.recorded(w.work)["targets"] == 7
    assert (w.work / "x77_probe_verdict.json").read_bytes() == before
    assert w.drive(_Runner(), work="new") == 3                 # a new work dir meets the HOLD


def test_a_work_dir_that_records_no_pooling_choice_is_held(probe_world):
    w = probe_world
    w.work.mkdir()
    (w.work / "plan.json").write_text(json.dumps({"schema": "x76_probe_plan_v1", "round": 4}))
    with pytest.raises(P.ProbeRefused, match="records no pooling choice: another plan") as exc:
        CLI.spec_for(4, w.work, repo=w.repo)
    assert exc.value.code == 5 and w.drive(_Runner()) == 5
    assert "[x77 probe] HOLD (exit 5): " in (w.work / "run.log").read_text()
    (w.work / "plan.json").write_text("{")
    assert w.drive(_Runner()) == 5
    (w.work / "plan.json").write_text(json.dumps({"pooling": {"targets": 6}}))
    assert w.drive(_Runner()) == 5
    assert CLI.recorded(w.tmp / "nowhere") is None and CLI.recorded(w.tmp / "nowhere", rehearsal=True) is None


def test_drive_resumes_and_refuses_another_registrations_chunk(probe_world):
    w = probe_world
    first = _Runner(rc={"r7111": 1})
    assert w.drive(first) == 4 and [c for c, _a, _k in first.played] == ["k0", "r7111"]
    k0 = (w.work / "ledger" / "end3__k0.json").read_bytes()
    chunk = json.loads(k0)
    (w.work / "ledger" / "end3__r7111.json").write_text(json.dumps(dict(chunk, cell="r7111",
                                                                       schema="x76_probe_chunk_v1")))
    assert w.drive(_Runner()) == 3 and "banked for another read" in (w.work / "run.log").read_text()
    (w.work / "ledger" / "end3__r7111.json").unlink()
    second = _Runner(rates={"k0": 0.9})
    assert w.drive(second) == 0 and [c for c, _a, _k in second.played] == ["r7111", "r7112"]
    assert (w.work / "ledger" / "end3__k0.json").read_bytes() == k0
    assert w.drive(_Runner(), work="other_round", k=5) == 3     # round 5 has a target here, and no responders of it


def test_a_rehearsal_never_yields_a_verdict_and_freezes_nothing_for_the_read(probe_world, rule):
    w = probe_world
    assert w.drive(_Runner(), rehearsal_games=4) == 0
    assert json.loads((w.work / "rehearsal.json").read_text())["schema"] == "x77_probe_rehearsal_v1"
    assert json.loads((w.work / "rehearsal_ledger" / "end3__k0.json").read_text())["schema"] == \
        "x77_probe_rehearsal_chunk_v1"
    assert not (w.work / "x77_probe_verdict.json").exists() and not (w.work / "ledger").exists()
    assert json.loads((w.work / "rehearsal_plan.json").read_text())["pooling"]["targets"] == 7
    assert CLI.recorded(w.work, rehearsal=True)["targets"] == 7 and CLI.recorded(w.work) is None
    w.commit()
    again = _Runner()
    assert w.drive(again, rehearsal_games=4) == 0 and again.played == []      # the rehearsal's own plan stands
    assert w.drive(_Runner()) == 0                                            # the READ reads the rule itself
    _check_verdict(w, rule, 8)


# ------------------------------------------------------------------------------------- the launch card, the CLI
def test_the_card_prints_both_launch_lines_and_runs_each_dry_run_without_reading_the_rule(probe_world, capsys):
    w, calls = probe_world, []
    refusals = ("  cuda devices : ✗ REFUSED (FATAL_CONFIG): CUDA_VISIBLE_DEVICES='' hides every GPU\n"
                "  inherited nice : ✗ REFUSED (FATAL_CONFIG): this shell runs at nice 19\n"
                "  ✗ DRY RUN — this command would NOT launch. Nothing was created or modified.\n")

    def run(argv, **kw):
        calls.append((list(argv), kw))
        return SimpleNamespace(returncode=3 if len(calls) == 1 else 0, stdout=refusals if len(calls) == 1 else "ok\n",
                               stderr="")

    x = CLI.x77_probe_spec()
    kw = dict(py="PY", spec=x, **w.kw)
    assert P.card(4, run=run, **kw) == 0 and calls == []            # no --dry-run: nothing is run
    out = capsys.readouterr().out
    teams = ",".join(P.banked()["team_paths"])
    for s in P.SEEDS:
        argv = P.responder_argv(s, w.t.path, w.t.step, teams=teams, spec=x)
        line = " ".join(["PY", "-m", "main.launcher", "--restart-interval-hours", "24", "--pin-commit", P.PIN, *argv])
        assert f"# rb_x35_x71_end3_s{s}\nlaunch : {line}\n" in out
        assert f"dry run: PY -m main.launcher --dry-run --restart-interval-hours 24 --pin-commit {P.PIN} " in out
        assert f"G6     : PY -m main.x77.probe record-check --seed {s}" in out
    assert f"target 'end3' = {w.t.path}" in out and f"sha256 {w.t.sha256}" in out
    assert f"responders +5,000,000 to {w.t.step + 5_000_000:,} at pin 9e97cad5" in out
    assert P.card(4, dry_run=True, run=run, **kw) == 3              # one dry run refused: the card says by what
    out = capsys.readouterr().out
    assert [a for a, _k in calls] == [["PY", *P.launch_argv(s, w.t.path, w.t.step, teams=teams, dry_run=True,
                                                            spec=x)] for s in P.SEEDS]
    assert "rb_x35_x71_end3_s7111: the dry run exited 3; refused by: cuda devices, inherited nice\n" in out
    assert out.rstrip().endswith("rb_x35_x71_end3_s7112: the dry run exited 0")


def test_the_x77_cli_prints_the_argv_judges_the_record_reads_the_rule_and_is_bound_to_x77(probe_world, capsys,
                                                                                         monkeypatch, tmp_path):
    w = probe_world
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(CLI, "repo_path", lambda *parts: w.repo.joinpath(*parts))
    common = ["--archive-root", str(w.root), "--models-dir", str(w.models)]
    # the card's commands need no pooling choice: two different verdicts on main (a HOLD for a read) do not stop them
    w.commit()
    w.commit(rel=f"{CLI.X76_DIR}/other.json", edit=lambda d: _bump(d, "end2"))
    assert CLI.main(["argv", "--round", "4", "--seed", "7112", *common]) == 0
    argv = capsys.readouterr().out.split()
    assert argv == P.responder_argv(7112, w.t.path, w.t.step, teams=",".join(P.banked()["team_paths"]),
                                    spec=CLI.x77_probe_spec())
    assert argv[-1] == "rb_x35_x71_end3_s7112" and argv[argv.index("--model") + 1] == w.t.path
    assert CLI.main(["card", "--round", "4", *common]) == 0 and "launch card, read round 4" in capsys.readouterr().out
    assert CLI.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 0
    assert "[x77 probe] rb_x35_x71_end3_s7111: the record holds the typed recipe (G6)" in capsys.readouterr().out
    assert CLI.main(["record-check", "--seed", "7111", "--models-dir", str(tmp_path)]) == 5
    capsys.readouterr()
    for cmd in (["plan", "--round", "4", *common], ["pooling"]):
        assert CLI.main(cmd) == 3
        assert "[x77 probe] REFUSED: 2 different X76 probe verdicts are committed" in capsys.readouterr().err
    git(w.repo, "rm", "-q", f"{CLI.X76_DIR}/other.json")
    git(w.repo, "commit", "-q", "-m", "one verdict of record")
    assert CLI.main(["plan", "--round", "4", *common]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["tag"] == "end3" and p["pooling"]["targets"] == 8
    assert CLI.main(["pooling"]) == 0
    out = capsys.readouterr().out
    line, _, body = out.partition("\n")
    assert line.startswith("[x77 probe] pooling NOW (recorded only by a drive's plan): 8 targets, t(0.975, 8) = 2.306, "
                           "X76's `end2` cells pooled: X76's probe verdict of record is committed, ")
    assert {k: v for k, v in json.loads(body).items() if k != "evaluated_at"} == {
        k: v for k, v in p["pooling"].items() if k != "evaluated_at"}
    assert CLI.main(["plan", "--round", "6", *common]) == 3 and "[x77 probe] REFUSED" in capsys.readouterr().err
    # `drive` reaches the shared driver under the spec the rule chose, the work dir's recorded choice first
    seen = {}
    drive = ["drive", "--round", "4", "--play-dir", str(w.play), *common]
    with monkeypatch.context() as m:
        m.setattr(P, "drive", lambda k, play, work, **kw: seen.update(k=k, work=work, **kw) or 0)
        assert CLI.main([*drive, "--work-dir", str(tmp_path / "w8")]) == 0
        assert seen["spec"].targets == EIGHT and seen["spec"].pooling["targets"] == 8
        assert (seen["k"], seen["work"]) == (4, tmp_path / "w8")
        (tmp_path / "w7").mkdir()
        (tmp_path / "w7" / "plan.json").write_text(json.dumps({"pooling": block(7)}))
        assert CLI.main([*drive, "--work-dir", str(tmp_path / "w7")]) == 0
        assert seen["spec"].targets == SEVEN and seen["spec"].pooling == block(7)
    # each CLI reads its own responders: X76's are here (its probe was read), X74's and X72's are not, and X77's
    # are nobody else's
    assert CLI76.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 0
    assert "[x76 probe] rb_x35_x71_end2_s7111" in capsys.readouterr().out
    assert CLI74.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 5
    assert P.main(["record-check", "--seed", "7111", "--models-dir", str(w.models)]) == 5


def test_the_cli_hook_gives_the_cards_commands_the_undecided_spec():
    for cmd in ("argv", "card", "record-check"):
        assert CLI._resolve(argparse.Namespace(cmd=cmd), {}).pooling is None
