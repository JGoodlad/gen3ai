"""The retention hold of REGISTERED FRESH CELLS whose read is not yet recorded (``tiers.OPEN_FRESH_CELLS``), on a
SYNTHETIC tree: no planner plans a deletion in one of their runs, no ``--apply`` path executes one, and a registered
card cannot be left out of the hold. Each test fails when its part of the hold is removed.

ONE card is open: X78 (``rb_x78_``, registered 2026-12-25), three fresh runs and a spare. Its read is ledgered, and the
prefix stays held by a standing instruction never to thin those runs; the open cards' section reads the committed
entry with no fixture and fails when it is removed.
PLAIN-1 (``rb_plain1_``) was RELEASED by its verdict (ledger 2026-12-28); the last section holds what the ordinary rules
must still keep of it: the finals and every file its looks played.
Q6-N and Q5-N are both read and released (2026-11-25), and X75's three forks of BOUNDARY-1's candidates
(``rb_x75_b1c_``, a read lineage held under this rule from 2026-12-07) were RELEASED when X75's Kakuna read was
recorded on 2026-12-14. The tests of the hold's FORCE open a synthetic card (the ``open_card`` fixture: one entry
put into the real dict for the test), so they do not depend on which real card is open; the registry tests read
the dicts as committed, and X75's section reads its release with no fixture: they fail when the prefix
returns to the open dict or leaves the released one.

    python -m pytest src/main/ops/archive_grooming/fresh_cell_hold_test.py -q

(in a linked worktree, first: export PYTHONPATH=$PWD/src)
"""

from __future__ import annotations

import json
import os

import pytest

from main.ops.archive_grooming import dryrun as ag
from main.ops.archive_grooming import tiers
from main.ops.archive_grooming.dryrun_test import make_run
from main.ops.archive_grooming.thin_run_test import check, make_fork, plan, zips
from main.ops.archive_grooming.tiered_test import _stamp_old, census
from utils.paths import repo_path

#: The synthetic OPEN card ``open_card`` registers: three runs and a spare-seed replacement, shaped as a real card's.
OPEN_PREFIX = "rb_q9n_"
OPEN_PREREG = os.path.join("designs", "research_state", "measurements", "q5n_epochs_fresh_2026-11-20", "PREREG.md")
HELD = ["rb_q9n_s5901", "rb_q9n_s5902", "rb_q9n_s5903", "rb_q9n_s5909"]
#: Q6-N's and Q5-N's runs and spares: each RELEASED by its STOPPED-AT-50M read (ledger 2026-11-24 and 2026-11-25),
#: back under the ordinary policies.
RELEASED = ["rb_q6n_s5211", "rb_q6n_s5212", "rb_q6n_s5213", "rb_q6n_s5219",
            "rb_q5n_s5201", "rb_q5n_s5202", "rb_q5n_s5203", "rb_q5n_s5209"]
#: Same-shaped runs outside the hold: the DROPPED wide arms and a pilot. Each test's control (a non-vacuous plan).
NEIGHBOURS = ["rb_q6w_s5214", "rb_q5w_s5204", "q6n_pilot_s5299"]
MEASUREMENTS = os.path.join("designs", "research_state", "measurements")
#: X75's three forks of BOUNDARY-1's candidates: held until X75's read was recorded (PREREG §3), RELEASED by that
#: record (ledger 2026-12-14, ``DOSE-BELOW-BAR``).
X75_PREFIX = "rb_x75_b1c_"
X75_PREREG = os.path.join(MEASUREMENTS, "x75_b1_dose_2026-12-07", "PREREG.md")
X75_FORKS = ["rb_x75_b1c_s5101", "rb_x75_b1c_s5102", "rb_x75_b1c_s5110"]
#: PLAIN-1's card (registered 2026-12-24): its three fresh runs and the registered spare, RELEASED by its verdict
#: (ledger 2026-12-28, ``BEHIND-CLOSING``).
PLAIN1_PREFIX = "rb_plain1_"
PLAIN1_RECORDS = [os.path.join(MEASUREMENTS, "plain1_2026-12-24", "record", look, "inputs.json")
                  for look in ("look_50M", "look_100M")]
PLAIN1_RUNS = ["rb_plain1_s5301", "rb_plain1_s5302", "rb_plain1_s5303", "rb_plain1_s5309"]
#: X78's card (registered 2026-12-25, OPEN): the three filtered runs its ``fresh_arm_x78.json`` names and the spare.
X78_PREFIX = "rb_x78_"
X78_PREREG = os.path.join(MEASUREMENTS, "x78_adv_filter_2026-12-25", "PREREG.md")
X78_ARM_FILE = os.path.join(MEASUREMENTS, "x78_adv_filter_2026-12-25", "fresh_arm_x78.json")
X78_RUNS = ["rb_x78_s5401", "rb_x78_s5402", "rb_x78_s5403", "rb_x78_s5409"]
#: prefix -> (its PREREG, its arm file, its runs with the spare last, the PREREG's words for the spare)
OPEN_CARDS = {X78_PREFIX: (X78_PREREG, X78_ARM_FILE, X78_RUNS, "spare 5409")}
OPEN_RUNS = [(prefix, name) for prefix, card in OPEN_CARDS.items() for name in card[2]]


@pytest.fixture
def open_card(monkeypatch):
    """One OPEN card for the test: an entry in the real ``tiers.OPEN_FRESH_CELLS``, removed again at teardown."""
    monkeypatch.setitem(tiers.OPEN_FRESH_CELLS, OPEN_PREFIX, OPEN_PREREG)
    return OPEN_PREFIX


def registered_arm_files() -> "list[str]":
    """Every committed ``fresh_arm_*.json`` a PREREG registered (it carries ``prereg``; a frame draft does not)."""
    root = str(repo_path(MEASUREMENTS))
    found = []
    for d in sorted(os.listdir(root)):
        folder = os.path.join(root, d)
        if os.path.isdir(folder):
            found += [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                      if f.startswith("fresh_arm_") and f.endswith(".json")]
    docs = {p: json.load(open(p)) for p in found}
    return [p for p, doc in docs.items() if doc.get("prereg")]


# ------------------------------------------------------------------------------------- the registry gate
def test_every_run_a_registered_fresh_arm_file_names_is_held_or_released():
    """The gate: dropping a card from ``OPEN_FRESH_CELLS`` without recording its release FAILS here, and so does
    registering a new card without holding its runs."""
    files = registered_arm_files()
    assert len(files) >= 2, files                     # Q6-N and Q5-N: the scan is not vacuous
    unheld = []
    for path in files:
        doc = json.load(open(path))
        for row in [*doc["fresh"], *(doc.get("own_control") or [])]:
            run = row["run"]
            if not tiers.fresh_cell_hold(run) and not run.startswith(tuple(tiers.RELEASED_FRESH_CELLS)):
                unheld.append(f"{run} ({os.path.relpath(path, str(repo_path('.')))})")
    assert not unheld, f"registered fresh-cell runs no retention hold covers: {unheld}"


def test_each_open_cell_names_its_prereg_and_each_release_its_record():
    assert set(tiers.OPEN_FRESH_CELLS) == set(OPEN_CARDS)              # edited only with a recorded release
    assert set(tiers.RELEASED_FRESH_CELLS) == {"rb_q6n_", "rb_q5n_", X75_PREFIX, PLAIN1_PREFIX}
    for prefix, prereg in tiers.OPEN_FRESH_CELLS.items():
        assert prefix.endswith("_") and os.path.isfile(str(repo_path(prereg))), (prefix, prereg)
    assert not set(tiers.OPEN_FRESH_CELLS) & set(tiers.RELEASED_FRESH_CELLS)
    assert all(where.strip() for where in tiers.RELEASED_FRESH_CELLS.values())


def test_the_synthetic_open_card_is_shaped_as_a_registered_one(open_card):
    """The fixture's entry passes the checks a committed entry must pass, and collides with no real card."""
    assert open_card.endswith("_") and os.path.isfile(str(repo_path(OPEN_PREREG)))
    assert open_card not in tiers.RELEASED_FRESH_CELLS and not open_card.startswith(tiers.BANKED_B1_PREFIXES)
    assert set(tiers.OPEN_FRESH_CELLS) == {open_card, *OPEN_CARDS}


@pytest.mark.parametrize("name", HELD)
def test_the_hold_covers_the_registered_runs_and_the_spares(open_card, name):
    assert "registered fresh cell" in (tiers.fresh_cell_hold(name) or "")
    assert tiers.retention_hold(name) == tiers.fresh_cell_hold(name)


@pytest.mark.parametrize("name", RELEASED)
def test_a_released_cell_is_no_longer_held(name):
    """A STOPPED-AT-50M read released each prefix: fails if ``rb_q6n_`` or ``rb_q5n_`` returns to
    ``OPEN_FRESH_CELLS``."""
    assert tiers.fresh_cell_hold(name) is None and tiers.retention_hold(name) is None
    where = tiers.RELEASED_FRESH_CELLS[name[:len("rb_q6n_")]]
    assert "ledger.md" in where and "STOPPED-AT-50M" in where


@pytest.mark.parametrize("name", RELEASED)
def test_an_open_card_does_not_hold_a_released_one(open_card, name):
    assert tiers.fresh_cell_hold(name) is None and tiers.retention_hold(name) is None


@pytest.mark.parametrize("name", NEIGHBOURS + ["rb_q9n", "rb_q9nx_s1", "xrb_q9n_s5901"])
def test_the_hold_is_the_prefix_and_nothing_wider(open_card, name):
    assert tiers.fresh_cell_hold(name) is None and tiers.retention_hold(name) is None


def test_retention_hold_is_also_the_banked_b1_rule():
    assert tiers.retention_hold("rb_b1c_s5101") == tiers.BANKED_B1_REASON
    assert tiers.fresh_cell_hold("rb_b1c_s5101") is None


# ------------------------------------------------------------------------------------- the three planners
@pytest.mark.parametrize("name", HELD)
def test_thin_run_refuses_a_fresh_cell_run(open_card, tmp_path, name):
    with pytest.raises(ag.ThinRefused, match="registered fresh cell"):
        check(make_fork(str(tmp_path), name), tmp_path)


def test_thin_run_refuses_a_fresh_cell_run_reached_through_a_symlink(open_card, tmp_path):
    real = make_fork(str(tmp_path / "elsewhere"), "rb_q9n_s5902")
    link = tmp_path / "rb_x35_alias_s1"
    os.symlink(real, link)
    with pytest.raises(ag.ThinRefused, match="registered fresh cell"):
        check(str(link), tmp_path)


def test_thin_run_still_plans_a_neighbour(tmp_path):
    run = make_fork(str(tmp_path), "rb_q6w_s5214")
    check(run, tmp_path)
    assert plan(run)["delete"]


def test_the_thin_run_cli_exits_3_and_deletes_nothing(open_card, tmp_path, capsys):
    models = tmp_path / "models"
    run = make_fork(str(models), "rb_q9n_s5902")
    before = zips(run)
    x35 = tmp_path / "x35"
    x35.mkdir()
    (x35 / "reference_population_none.json").write_text(json.dumps({"a_block": []}))
    rc = ag.main(["--thin-run", "rb_q9n_s5902", "--models-dir", str(models), "--repo-root", str(tmp_path),
                  "--x35-dir", str(x35), "--log-dir", str(tmp_path / "log"), "--apply"])
    assert rc == 3 and "registered fresh cell" in capsys.readouterr().err
    assert zips(run) == before and not (tmp_path / "log").exists()


def _old_tree(tmp_path, runs):
    models = tmp_path / "models"
    models.mkdir()
    for run in runs:
        make_run(str(models), run, latest_step=25000)
    repo = tmp_path / "repo"
    repo.mkdir()
    _stamp_old(str(models))
    return str(models), str(repo)


def test_the_standing_policy_never_closes_a_fresh_cell_run(open_card, tmp_path):
    models, repo = _old_tree(tmp_path, HELD + NEIGHBOURS)
    c = ag.build_census(models, repo, recent_days=0)
    for run in HELD:
        r = c["runs"][run]
        assert r["status"] == "REFERENCED" and not r["plan"]["delete"], run
        assert any("registered fresh cell" in why for why in r["status_reasons"])
    for run in NEIGHBOURS:
        assert c["runs"][run]["status"] == "CLOSED" and c["runs"][run]["plan"]["delete"], run


def test_the_tiered_policy_gives_a_fresh_cell_run_no_plan(open_card, tmp_path):
    models, repo = _old_tree(tmp_path, HELD + NEIGHBOURS)
    c = census(models, repo)
    for run in HELD:
        r = c["runs"][run]
        assert r["plan"]["delete"] == [] and "REVIEW HOLD" in r["plan"]["skipped"] and r["tier"] == 1, run
        assert "registered fresh cell" in r["review_hold"]
    for run in NEIGHBOURS:
        assert c["runs"][run]["plan"]["delete"], run


# ------------------------------------------------------------------------------------- the two apply paths
def _files(root: str) -> "list[str]":
    return sorted(os.path.join(dp, f) for dp, _d, fs in os.walk(root) for f in fs)


@pytest.mark.parametrize("policy", ["standing", "tiered"])
def test_apply_plan_refuses_a_plan_that_names_a_held_run(open_card, tmp_path, policy):
    """The execution-time re-check: a plan for a held run (forged here from a neighbour's) deletes NOTHING."""
    models, repo = _old_tree(tmp_path, ["rb_q9n_s5903", "rb_q6w_s5214"])
    c = ag.build_census(models, repo, recent_days=0) if policy == "standing" else census(models, repo)
    forged = c["runs"]["rb_q6w_s5214"]["plan"]["delete"]
    assert forged
    c["runs"]["rb_q9n_s5903"]["plan"]["delete"] = list(forged)
    c["runs"] = {"rb_q9n_s5903": c["runs"]["rb_q9n_s5903"], "rb_q6w_s5214": c["runs"]["rb_q6w_s5214"]}
    before = _files(models)
    with pytest.raises(ag.UnsafeDeletion, match="HELD"):
        ag.apply_plan(c)
    assert _files(models) == before


@pytest.mark.parametrize("name", ["rb_q9n_s5901", "rb_b1w_s5103"])
def test_apply_thin_run_refuses_a_plan_for_a_held_run(open_card, tmp_path, name):
    run = make_fork(str(tmp_path), name)
    p = plan(run)                                        # the planner itself has no hold: the refusal is the check's
    assert p["delete"]
    before = zips(run)
    with pytest.raises(ag.UnsafeDeletion, match="HELD"):
        ag.apply_thin_run(p, str(tmp_path / "log"))
    assert zips(run) == before and not (tmp_path / "log").exists()


# ------------------------------------------------------------------------------------- the open cards (committed)
@pytest.mark.parametrize("prefix", sorted(OPEN_CARDS))
def test_an_open_cards_entry_names_its_registration_and_covers_what_its_arm_file_names(prefix):
    """Fails when the entry is removed, renamed or pointed at another file, or when the registered arm file names
    a run the prefix does not cover."""
    prereg, arm_file, runs, spare = OPEN_CARDS[prefix]
    assert tiers.OPEN_FRESH_CELLS.get(prefix) == prereg.replace(os.sep, "/")
    assert os.path.isfile(str(repo_path(prereg)))
    assert prefix not in tiers.RELEASED_FRESH_CELLS
    doc = json.load(open(str(repo_path(arm_file))))
    named = [row["run"] for row in [*doc["fresh"], *(doc.get("own_control") or [])]]
    assert named == runs[:3] and all(run.startswith(prefix) for run in named)
    assert spare in open(str(repo_path(prereg))).read(), "the registered spare the hold also covers"


@pytest.mark.parametrize("prefix, name", OPEN_RUNS)
def test_an_open_cards_runs_and_its_spare_are_held_until_the_verdict_is_ledgered(prefix, name):
    why = tiers.fresh_cell_hold(name)
    assert why and OPEN_CARDS[prefix][0].replace(os.sep, "/") in why and prefix in why
    assert tiers.retention_hold(name) == why


@pytest.mark.parametrize("prefix, name", OPEN_RUNS)
def test_thin_run_refuses_an_open_cards_run(tmp_path, prefix, name):
    with pytest.raises(ag.ThinRefused, match=prefix):
        check(make_fork(str(tmp_path), name), tmp_path)


def test_no_planner_plans_an_open_cards_run(tmp_path):
    """The standing and the tiered policy on a synthetic tree: the open cards' runs get no plan, a neighbour does."""
    held = [name for _prefix, name in OPEN_RUNS]
    models, repo = _old_tree(tmp_path, held + ["rb_x73_ctl_s7361"])
    standing = ag.build_census(models, repo, recent_days=0)
    tiered = census(models, repo)
    for run in held:
        assert standing["runs"][run]["status"] == "REFERENCED" and not standing["runs"][run]["plan"]["delete"], run
        assert tiered["runs"][run]["plan"]["delete"] == [] and "REVIEW HOLD" in tiered["runs"][run]["plan"]["skipped"]
    assert standing["runs"]["rb_x73_ctl_s7361"]["plan"]["delete"] and tiered["runs"]["rb_x73_ctl_s7361"]["plan"]["delete"]


@pytest.mark.parametrize("name", ["rb_plain1", "rb_plain1x_s5301", "rb_plain_s5301", "xrb_plain1_s5301",
                                  "plain1_smoke_s5301", "rb_x78", "rb_x78smoke", "rb_x78off_arm", "xrb_x78_s5401",
                                  "rb_x780_s5401", "rb_b1w_s5103x", "rb_x74_swapdose_s7371"])
def test_an_open_cards_hold_is_its_prefix_and_nothing_wider(name):
    assert tiers.fresh_cell_hold(name) is None


# ------------------------------------------------------------------------------------- X75's forks (released)
def test_x75s_release_names_its_recorded_read():
    """Fails when the prefix returns to the open dict, leaves the released one, or loses its ledger citation."""
    assert X75_PREFIX not in tiers.OPEN_FRESH_CELLS
    where = tiers.RELEASED_FRESH_CELLS.get(X75_PREFIX, "")
    assert "ledger.md" in where and "2026-12-14 READ" in where and "DOSE-BELOW-BAR" in where
    assert os.path.isfile(str(repo_path(X75_PREREG)))


@pytest.mark.parametrize("name", X75_FORKS)
def test_x75s_fork_runs_are_released_by_their_recorded_read(name):
    assert tiers.fresh_cell_hold(name) is None and tiers.retention_hold(name) is None


@pytest.mark.parametrize("name", X75_FORKS)
def test_thin_run_no_longer_refuses_an_x75_fork_run(tmp_path, name):
    """The release returns the forks to the ordinary policy: the hold's check passes and the planner plans."""
    run = make_fork(str(tmp_path), name)
    check(run, tmp_path)
    assert plan(run)["delete"]


@pytest.mark.parametrize("name", X75_FORKS)
def test_an_open_card_does_not_hold_an_x75_fork_run(open_card, name):
    assert tiers.fresh_cell_hold(name) is None and tiers.retention_hold(name) is None


def test_the_planners_plan_an_x75_fork_run_as_they_plan_a_neighbour(tmp_path):
    """The standing and the tiered policy on a synthetic tree: no hold keeps the forks out of a plan any more."""
    models, repo = _old_tree(tmp_path, X75_FORKS + ["rb_x73_ctl_s7361"])
    standing = ag.build_census(models, repo, recent_days=0)
    tiered = census(models, repo)
    for run in X75_FORKS + ["rb_x73_ctl_s7361"]:
        assert standing["runs"][run]["status"] == "CLOSED" and standing["runs"][run]["plan"]["delete"], run
        assert not any("registered fresh cell" in why for why in standing["runs"][run]["status_reasons"]), run
        assert tiered["runs"][run]["plan"]["delete"] and not tiered["runs"][run].get("review_hold"), run


def test_x75s_parents_stay_under_the_banked_b1_rule():
    """The forks' PARENTS are BOUNDARY-1's protected runs: held by the banked rule, which X75's release does not
    touch (thin-run still refuses them, ``thin_run_test.py::test_boundary1_banked_cells_are_refused``)."""
    for name in ("rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110"):
        assert tiers.retention_hold(name) == tiers.BANKED_B1_REASON and tiers.fresh_cell_hold(name) is None


# ------------------------------------------------------------------------------------- PLAIN-1 (released)
def test_plain1s_release_names_its_ledgered_verdict():
    """Fails when the prefix returns to the open dict, leaves the released one, or cites no such ledger heading."""
    assert PLAIN1_PREFIX not in tiers.OPEN_FRESH_CELLS
    where = tiers.RELEASED_FRESH_CELLS.get(PLAIN1_PREFIX, "")
    assert "ledger.md" in where and "2026-12-28 VERDICT" in where and "BEHIND-CLOSING" in where
    ledger = open(str(repo_path("designs/research_state/ledger.md"))).read()
    assert "### 2026-12-28 · VERDICT · **PLAIN-1 ENDS `BEHIND-CLOSING`" in ledger
    assert all(tiers.fresh_cell_hold(n) is None and tiers.retention_hold(n) is None for n in PLAIN1_RUNS)


@pytest.mark.parametrize("name", PLAIN1_RUNS[:3])
def test_plain1s_finals_and_every_file_its_looks_played_stay_kept(tmp_path, name):
    """The release returns the run to the ordinary rules, which keep its ``final_model*.zip`` and, by the COMMITTED records'
    own ``[step, sha256]`` rows (``named_refs`` rule 3), each checkpoint a look played; a neighbour step goes."""
    played = {f[name][0] for path in PLAIN1_RECORDS
              for f in json.load(open(str(repo_path(path))))["files"].values() if name in f}
    assert {s // 1_000_000 for s in played} == {12, 18, 25, 35, 42, 50, 70, 85, 100}
    models, repo = tmp_path / "models", tmp_path / "repo"
    run = make_fork(str(models), name, fork_step=0)
    extra = [os.path.join(run, "checkpoints", f"checkpoint_{s}_steps.zip") for s in sorted(played)]
    others = [os.path.join(run, "checkpoints", f"checkpoint_{s + 1_000_000}_steps.zip") for s in sorted(played)[2:5]]
    for p in [*extra, *others]:
        open(p, "wb").write(os.path.basename(p).encode())
    open(os.path.join(run, "final_model_interrupted.zip"), "wb").write(b"f")
    for i, path in enumerate(PLAIN1_RECORDS):
        dst = repo / f"designs/research_state/measurements/p/{i}/inputs.json"
        dst.parent.mkdir(parents=True)
        dst.write_text(open(str(repo_path(path))).read())
    check(run, models)
    got = ag.build_thin_plan(run, str(models), str(repo), set())
    assert {os.path.basename(p) for p in extra} <= set(got["named_protected"])
    assert not {os.path.basename(p) for p in extra} & set(got["delete"])
    assert {os.path.basename(p) for p in others} <= set(got["delete"]), "the plan is not vacuous"
    assert not any("final_model" in n for n in got["delete"])
