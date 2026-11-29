"""Unit tests for the best-response-gap engine — synthetic run dirs, no models, no battles."""
from __future__ import annotations

import json
import os

import pytest

from agents.training import best_response_gap as brg
from agents.training.best_response_gap import (
    RunReadError, SeriesError, UnmatchedBudgetError, UnmatchedDoseError, UnmatchedRegimeError,
)

TEAM_TEXT = "Zapdos @ Leftovers\nAbility: Pressure\n- Thunderbolt\n"

TEAMSETS = {
    "offense": {"anchor": "aaaa1111", "hashes": ["aaaa1111", "aaaa2222"]},
    "stall": {"anchor": "bbbb1111", "hashes": ["bbbb1111", "bbbb2222"]},
}


def _teamsets_file(tmp_path) -> str:
    path = tmp_path / "teamsets.json"
    path.write_text(json.dumps(TEAMSETS))
    return str(path)


def _team_files(tmp_path, stems):
    out = []
    d = tmp_path / "teams"
    d.mkdir(exist_ok=True)
    for stem in stems:
        f = d / f"{stem}.txt"
        f.write_text(TEAM_TEXT)
        out.append(str(f))
    return out


def make_run(tmp_path, name, *, target_run, target_step, fork_step, num_timesteps,
             cycles, team_stems, lr=2.5e-4, batch_size=2048, grad_accum=32, n_epochs=10,
             bot_fraction=0.5, external=None, role="exploiter", with_target=True, extra_cli=None,
             sidecars=True, tb_lrs=None):
    """One synthetic exploiter run directory: metadata.json + sidecars + eval_results.jsonl.

    ``cycles`` is ``[(step, wins, games), …]``; ``external`` overrides the ``ext_*`` label so a
    target/series disagreement can be exercised. ``sidecars=False`` is a run whose per-checkpoint
    sidecars are gone (the 2026-10-09 pre-Rustboro cleanup): its shape then comes from a
    ``snapshot_history`` row per cycle, and ``tb_lrs`` (``[lr, …]``, one per update) writes the TB
    ``train/learning_rate`` curve ``main.dose`` reads the LR from.
    """
    run = tmp_path / name
    (run / "checkpoints").mkdir(parents=True)
    teams = _team_files(tmp_path, team_stems)
    target_block = {
        "path": f"models/{target_run}/final_model.zip",
        "resolved_path": f"/models/{target_run}/final_model.zip",
        "run_dir": f"/models/{target_run}", "run_name": target_run,
        "resolved_file": f"/models/{target_run}/final_model.zip",
        "resolved_num_timesteps": target_step, "num_timesteps": target_step,
        "resolution_rung": "explicit_zip", "resolution_rule": "explicit_zip",
    }
    meta = {
        "num_timesteps": num_timesteps,
        "cli_args": {"trainee_teams": ",".join(teams), "eval_sentinel_greedy": True,
                     "exploiter_keep_bots": True, "exploiter_bot_fraction": bot_fraction,
                     **(extra_cli or {})},
        "lineage": {"schema": 1, "role": role, "fork_step": fork_step,
                    "fork_parent": target_block, "teachers": [],
                    "exploiter_target": target_block if with_target else None,
                    "ancestry": []},
    }
    rows = {f"checkpoint_{step}_steps.zip": {
        "num_timesteps": step, "lr": lr, "batch_size": batch_size,
        "grad_accum_steps": grad_accum, "n_epochs": n_epochs} for step, _w, _g in cycles}
    if not sidecars:
        meta["snapshot_history"] = rows
        (run / "checkpoints").rmdir()
    (run / "metadata.json").write_text(json.dumps(meta))
    if sidecars:
        for name, row in rows.items():
            (run / "checkpoints" / name.replace(".zip", ".json")).write_text(json.dumps(row))
    if tb_lrs is not None:
        from agents.training.tb_inherit_test import _write_events
        _write_events(str(run / "tb"), [(1000 * (i + 1), "train/learning_rate", v)
                                        for i, v in enumerate(tb_lrs)])
    label = external or f"ext_{target_run}"
    with open(run / "eval_results.jsonl", "w") as fh:
        for step, w, g in cycles:
            fh.write(json.dumps({"step": step, "n_games": g, "bots": {},
                                 "externals": {label: {"win_rate": w / g, "counts": [w, g]}}})
                     + "\n")
    return str(run)


# ------------------------------------------------------------------ reading one run

def test_reads_target_budget_dose_and_series(tmp_path):
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=75_000_000,
                 fork_step=75_000_000, num_timesteps=83_000_000,
                 cycles=[(76_000_000, 64, 100), (82_000_000, 74, 100)],
                 team_stems=["aaaa1111"])
    run = brg.read_exploiter(d, TEAMSETS)
    assert run.target_run == "gen1"
    assert run.target_step == 75_000_000
    assert run.budget == 8_000_000
    assert run.archetype == "offense" and run.membership == "1/2"
    assert [p.rate for p in run.series] == [0.64, 0.74]
    assert run.endpoint().rate == 0.74
    assert run.pooled() == (138, 200)
    # dose = lr_median * n_epochs / (batch * grad_accum)
    assert run.dose_rate == pytest.approx(2.5e-4 * 10 / (2048 * 32))


def test_pre_fork_rows_are_the_parents_and_are_excluded(tmp_path):
    """A row at or below fork_step belongs to the PARENT. Crediting it to the best responder
    would report the parent's rate as a best-response gap."""
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=75_000_000,
                 fork_step=75_000_000, num_timesteps=83_000_000,
                 cycles=[(74_000_000, 50, 100), (75_000_000, 51, 100), (82_000_000, 74, 100)],
                 team_stems=["aaaa1111"])
    run = brg.read_exploiter(d, TEAMSETS)
    assert [p.post_fork for p in run.series] == [False, False, True]
    assert run.pooled() == (74, 100)
    assert run.endpoint().step == 82_000_000


def test_all_rows_pre_fork_refuses(tmp_path):
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=75_000_000,
                 fork_step=90_000_000, num_timesteps=99_000_000,
                 cycles=[(76_000_000, 64, 100)], team_stems=["aaaa1111"])
    with pytest.raises(SeriesError, match="PARENT"):
        brg.read_exploiter(d, TEAMSETS)


def test_series_naming_a_different_external_refuses(tmp_path):
    """The recorded target and the evaluated external must be the SAME opponent — reading
    whichever ext_* happens to be present would silently measure something else."""
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=75_000_000,
                 fork_step=75_000_000, num_timesteps=83_000_000,
                 cycles=[(82_000_000, 74, 100)], team_stems=["aaaa1111"],
                 external="ext_someone_else")
    with pytest.raises(SeriesError, match="ext_someone_else"):
        brg.read_exploiter(d, TEAMSETS)


def test_a_non_exploiter_run_refuses(tmp_path):
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=75_000_000,
                 fork_step=75_000_000, num_timesteps=83_000_000,
                 cycles=[(82_000_000, 74, 100)], team_stems=["aaaa1111"],
                 role="fork", with_target=False)
    with pytest.raises(RunReadError, match="not an exploiter run"):
        brg.read_exploiter(d, TEAMSETS)


def test_missing_run_dir_refuses_by_name(tmp_path):
    with pytest.raises(RunReadError, match="no such run directory"):
        brg.read_exploiter(str(tmp_path / "nope"), TEAMSETS)


# ------------------------------------------------------------------ archetypes / grouping

def test_archetype_membership_and_unassigned():
    assert brg.archetype_of(["x/aaaa1111.txt"], TEAMSETS) == ("offense", "1/2")
    assert brg.archetype_of(["x/aaaa1111.txt", "x/aaaa2222.txt"], TEAMSETS) == ("offense", "2/2")
    name, why = brg.archetype_of(["x/aaaa1111.txt", "x/bbbb1111.txt"], TEAMSETS)
    assert name is None and "none" in why
    assert brg.archetype_of([], TEAMSETS)[0] is None


def _two_rounds(tmp_path):
    """Round 1 (target @75M) and round 2 (target @95M), two archetypes each, matched dose."""
    runs = []
    for step, fork, end, tag, cyc in (
            (75_000_000, 75_000_000, 83_000_000, "gen1",
             {"offense": (74, 100), "stall": (72, 100)}),
            (95_000_000, 95_000_000, 103_000_000, "gen2",
             {"offense": (66, 100), "stall": (46, 100)})):
        for arch, (w, g) in cyc.items():
            stem = "aaaa1111" if arch == "offense" else "bbbb1111"
            runs.append(make_run(tmp_path, f"{tag}_{arch}", target_run=tag, target_step=step,
                                 fork_step=fork, num_timesteps=end,
                                 cycles=[(end - 1_000_000, w, g)], team_stems=[stem]))
    return [brg.read_exploiter(d, TEAMSETS) for d in runs]


def test_rounds_are_inferred_from_the_targets_step(tmp_path):
    runs = _two_rounds(tmp_path)
    rounds = brg.assign_rounds(runs)
    by_run = {r.run: rounds[brg.target_key(r)] for r in runs}
    assert by_run == {"gen1_offense": 1, "gen1_stall": 1, "gen2_offense": 2, "gen2_stall": 2}


def test_rounds_override_wins(tmp_path):
    runs = _two_rounds(tmp_path)
    rounds = brg.assign_rounds(runs, {"gen2": 7})
    assert {rounds[brg.target_key(r)] for r in runs if r.target_run == "gen2"} == {7}


def test_target_key_separates_two_steps_of_one_run(tmp_path):
    """A bare run dir resolves to the run's LAST SNAPSHOT, which moves; the FILE is the identity."""
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="gen", target_step=10,
                                    fork_step=10, num_timesteps=20,
                                    cycles=[(15, 6, 10)], team_stems=["aaaa1111"]), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="gen", target_step=30,
                                    fork_step=30, num_timesteps=40,
                                    cycles=[(35, 6, 10)], team_stems=["bbbb1111"]), TEAMSETS)
    assert brg.target_key(a) != brg.target_key(b)
    assert brg.assign_rounds([a, b])[brg.target_key(b)] == 2


# ------------------------------------------------------------------ the matched gate

def test_matched_rounds_pass(tmp_path):
    assert brg.check_matched(_two_rounds(tmp_path)) == []


def test_dose_mismatch_refuses(tmp_path):
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 7, 10)],
                                    team_stems=["aaaa1111"], lr=2.5e-4), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=40, cycles=[(35, 5, 10)],
                                    team_stems=["bbbb1111"], lr=5.5e-5), TEAMSETS)
    with pytest.raises(UnmatchedDoseError, match="4.5[0-9]x apart"):
        brg.check_matched([a, b])
    found = brg.check_matched([a, b], allow_unmatched=True)
    assert [m.kind for m in found] == ["dose"]
    assert "dose" in found[0].message().lower()


# ----- WHICH LR record a dose was read from (the 2026-10-09 cleanup deleted the sidecars) -----

def _exploiter(tmp_path, name, *, lr=2.5e-4, **kw):
    return brg.read_exploiter(make_run(
        tmp_path, name, target_run=f"g_{name}", target_step=10, fork_step=10, num_timesteps=20,
        cycles=[(15, 7, 10)], team_stems=["aaaa1111"], lr=lr, **kw), TEAMSETS)


def test_the_dose_source_is_read_and_recorded(tmp_path):
    a = _exploiter(tmp_path, "a")
    b = _exploiter(tmp_path, "b", sidecars=False, tb_lrs=[2.5e-4] * 5)
    assert (a.dose_source, b.dose_source) == ("sidecars", "tb")
    assert a.to_json()["dose_source"] == "sidecars" and b.to_json()["dose_source"] == "tb"


def test_two_exploiters_read_from_the_SAME_full_resolution_record_are_matched(tmp_path):
    a = _exploiter(tmp_path, "a", sidecars=False, tb_lrs=[5e-5] * 4 + [8e-5])
    b = _exploiter(tmp_path, "b", sidecars=False, tb_lrs=[5e-5] * 4 + [8e-5])
    assert a.dose_source == b.dose_source == "tb"
    assert brg.check_matched([a, b]) == []


def test_a_sidecar_dose_beside_a_TB_dose_is_REFUSED_even_when_the_numbers_agree(tmp_path):
    """Two statistics of one trajectory: never silently set side by side (owner 2026-10-09)."""
    a = _exploiter(tmp_path, "a", lr=5e-5)
    b = _exploiter(tmp_path, "b", sidecars=False, tb_lrs=[5e-5] * 5)
    assert a.dose_rate == pytest.approx(b.dose_rate)
    with pytest.raises(UnmatchedDoseError, match="'sidecars' vs 'tb'"):
        brg.check_matched([a, b])
    assert [m.kind for m in brg.check_matched([a, b], allow_unmatched=True)] == ["dose"]


def test_a_dose_read_from_the_CAPPED_history_is_refused_against_any_other(tmp_path):
    """No sidecars and no TB curve: `main.dose` falls back to the capped history. The meter reports
    it (one run, one reading) but will not compare it."""
    a = _exploiter(tmp_path, "a", sidecars=False)
    b = _exploiter(tmp_path, "b", sidecars=False)
    assert a.dose_source == b.dose_source == "snapshot_history"
    with pytest.raises(UnmatchedDoseError, match="CAPPED"):
        brg.check_matched([a, b])
    assert brg.check_matched([a]) == []


def test_a_run_that_states_no_dose_source_is_not_judged_on_it(tmp_path):
    a = _exploiter(tmp_path, "a")
    b = _exploiter(tmp_path, "b")
    a.dose_source = b.dose_source = None
    assert brg.check_matched([a, b]) == []


def test_budget_mismatch_refuses(tmp_path):
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=1_000_010, cycles=[(500_000, 7, 10)],
                                    team_stems=["aaaa1111"]), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=2_000_030, cycles=[(1_000_000, 5, 10)],
                                    team_stems=["bbbb1111"]), TEAMSETS)
    with pytest.raises(UnmatchedBudgetError, match="post-fork steps"):
        brg.check_matched([a, b])


def test_regime_mismatch_refuses(tmp_path):
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 7, 10)],
                                    team_stems=["aaaa1111"], bot_fraction=0.5), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=40, cycles=[(35, 5, 10)],
                                    team_stems=["bbbb1111"], bot_fraction=0.9), TEAMSETS)
    with pytest.raises(UnmatchedRegimeError, match="exploiter_bot_fraction"):
        brg.check_matched([a, b])


def test_a_recorded_temperature_curriculum_is_a_different_regime(tmp_path):
    """The curriculum's flags are DELETED (P11c) but an old run's record still carries them: a run that
    annealed its target's temperature is not comparable with one that recorded none (every run after
    the deletion)."""
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 7, 10)], team_stems=["aaaa1111"],
                                    extra_cli={"exploiter_temp_start": 2.0, "exploiter_temp_mode": "fixed",
                                               "exploiter_temp_end": 1.0}), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=40, cycles=[(35, 5, 10)], team_stems=["bbbb1111"]), TEAMSETS)
    with pytest.raises(UnmatchedRegimeError, match="exploiter_temp_curriculum"):
        brg.check_matched([a, b])


def test_cycle_sample_size_is_part_of_the_regime(tmp_path):
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 70, 100)],
                                    team_stems=["aaaa1111"]), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=40, cycles=[(35, 20, 40)],
                                    team_stems=["bbbb1111"]), TEAMSETS)
    with pytest.raises(UnmatchedRegimeError, match="cycle_games"):
        brg.check_matched([a, b])


# ------------------------------------------------------------------ statistics

def test_newcombe_brackets_the_point_and_is_asymmetric_near_the_edge():
    d, lo, hi = brg.newcombe_diff_ci(74, 100, 50, 100)
    assert lo < d < hi
    assert d == pytest.approx(0.24)
    # at the boundary a Wald interval would run past 1; Newcombe's does not.
    d2, lo2, hi2 = brg.newcombe_diff_ci(100, 100, 50, 100)
    assert hi2 <= 1.0 + 1e-9 and lo2 < d2


def test_paired_delta_point_is_the_mean_of_the_pairs():
    pairs = [((66, 100), (74, 100)), ((46, 100), (72, 100))]
    point, lo, hi = brg.paired_delta_ci(pairs, draws=4000)
    assert point == pytest.approx(((0.66 - 0.74) + (0.46 - 0.72)) / 2)
    assert lo < point < hi


def test_paired_delta_refuses_a_single_pair():
    assert brg.paired_delta_ci([((6, 10), (7, 10))]) == (None, None, None)


def test_paired_delta_is_wider_than_the_within_cell_interval_alone():
    """The outer level (resampling archetypes) is what a pooled binomial CI would omit; a
    two-archetype delta with a big spread must not read as tight as a 200-battle binomial."""
    spread = brg.paired_delta_ci([((90, 100), (50, 100)), ((10, 100), (50, 100))], draws=4000)
    tight = brg.paired_delta_ci([((50, 100), (50, 100)), ((50, 100), (50, 100))], draws=4000)
    assert (spread[2] - spread[1]) > (tight[2] - tight[1])


# ------------------------------------------------------------------ the report

def test_report_gap_delta_and_verdict(tmp_path):
    runs = _two_rounds(tmp_path)
    doc = brg.build_report(runs, stat="pooled", draws=4000)
    assert [b["round"] for b in doc["rounds"]] == [1, 2]
    r1 = {row["archetype"]: row for row in doc["rounds"][0]["rows"]}
    assert r1["offense"]["gap"] == pytest.approx(0.24)
    assert r1["offense"]["gap_lo"] < r1["offense"]["gap"] < r1["offense"]["gap_hi"]
    d = doc["deltas"][0]
    assert d["earlier_round"] == 1 and d["later_round"] == 2 and d["n_pairs"] == 2
    per = {p["archetype"]: p for p in d["per_archetype"]}
    assert per["offense"]["delta"] == pytest.approx(-0.08)
    assert per["stall"]["delta"] == pytest.approx(-0.26)
    assert d["mean_delta"] == pytest.approx(-0.17)
    assert d["hi"] < 0 and "GAP FELL" in d["verdict"]


def test_report_not_detected_when_the_interval_straddles(tmp_path):
    runs = _two_rounds(tmp_path)
    for r in runs:                      # flatten both rounds onto the same rate
        r.series = [brg.SeriesPoint(step=p.step, wins=50, games=100, post_fork=True)
                    for p in r.series]
    doc = brg.build_report(runs, stat="pooled", draws=4000)
    assert "NOT DETECTED" in doc["deltas"][0]["verdict"]


def _round_pair(tmp_path, r1, r2, tag=""):
    """Round 1 (target @75M) and round 2 (@95M); ``r1`` / ``r2`` are ``{team_stem: wins}`` of n = 100."""
    runs = []
    for step, end, gen, cyc in ((75_000_000, 83_000_000, "gen1", r1), (95_000_000, 103_000_000, "gen2", r2)):
        for stem, w in cyc.items():
            runs.append(brg.read_exploiter(make_run(
                tmp_path, f"{tag}{gen}_{stem}", target_run=gen, target_step=step, fork_step=step,
                num_timesteps=end, cycles=[(end - 1_000_000, w, 100)], team_stems=[stem]), TEAMSETS))
    return runs


def test_a_one_archetype_round_pair_is_READ_as_that_archetypes_newcombe_interval(tmp_path):
    """F1 (2026-10-26): one shared archetype used to print only UNREADABLE. Revert-proof: the verdict, the point and
    the interval are the archetype's own Newcombe row, labelled SINGLE-ARCHETYPE, and the basis says so."""
    runs = _round_pair(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 46})
    d = brg.build_report(runs, draws=200)["deltas"][0]
    [row] = d["per_archetype"]
    assert d["n_pairs"] == 1 and d["basis"] == brg.SINGLE_ARCHETYPE
    assert (d["mean_delta"], d["lo"], d["hi"]) == (row["delta"], row["lo"], row["hi"])
    assert d["mean_delta"] == pytest.approx(-0.28) and d["hi"] < 0
    assert "UNREADABLE" not in d["verdict"] and "GAP FELL" in d["verdict"] and "SINGLE-ARCHETYPE READ" in d["verdict"]


def test_a_one_archetype_round_pair_that_straddles_zero_says_so(tmp_path):
    runs = _round_pair(tmp_path, {"aaaa1111": 52}, {"aaaa1111": 50})
    d = brg.build_report(runs, draws=200)["deltas"][0]
    assert d["verdict"].startswith("NOT DETECTED") and "SINGLE-ARCHETYPE" in d["verdict"]


def test_two_rounds_with_NO_shared_archetype_are_NOT_APPLICABLE_not_unreadable(tmp_path):
    runs = _round_pair(tmp_path, {"aaaa1111": 74}, {"bbbb1111": 46})
    d = brg.build_report(runs, draws=200)["deltas"][0]
    assert d["verdict"] == brg.NOT_APPLICABLE and d["mean_delta"] is None and d["basis"] is None
    assert d["unpaired"] == ["offense", "stall"]


def test_two_shared_archetypes_still_use_the_paired_bootstrap(tmp_path):
    runs = _round_pair(tmp_path, {"aaaa1111": 74, "bbbb1111": 72}, {"aaaa1111": 66, "bbbb1111": 46})
    d = brg.build_report(runs, draws=200)["deltas"][0]
    assert d["basis"] == brg.PAIRED_BOOTSTRAP and d["n_pairs"] == 2


def test_endpoint_stat_uses_the_last_cycle_only(tmp_path):
    d = make_run(tmp_path, "r1", target_run="gen1", target_step=10, fork_step=10,
                 num_timesteps=20, cycles=[(12, 10, 100), (15, 74, 100)],
                 team_stems=["aaaa1111"])
    run = brg.read_exploiter(d, TEAMSETS)
    doc = brg.build_report([run], stat="endpoint")
    row = doc["rounds"][0]["rows"][0]
    assert (row["wins"], row["games"]) == (74, 100)
    assert row["pooled_rate"] == pytest.approx(0.42)
    assert doc["rounds"][0]["rows"][0]["gap"] == pytest.approx(0.24)


def test_report_carries_the_mismatches_and_the_teamset_size_caveat(tmp_path):
    """A permitted-but-unmatched comparison must carry its confounds INTO the artifact."""
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 74, 100)],
                                    team_stems=["aaaa1111"], lr=2.5e-4), TEAMSETS)
    b = brg.read_exploiter(make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30,
                                    num_timesteps=40, cycles=[(35, 66, 100)],
                                    team_stems=["aaaa1111", "aaaa2222"], lr=5.5e-5), TEAMSETS)
    found = brg.check_matched([a, b], allow_unmatched=True)
    doc = brg.build_report([a, b], mismatches=found, draws=2000)
    assert doc["unmatched"] is True
    assert any("dose" == m["kind"] for m in doc["mismatches"])
    assert any("TEAMSET SIZE changed" in c for c in doc["caveats"])


def test_unassigned_archetype_is_reported_and_not_paired(tmp_path):
    a = brg.read_exploiter(make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10,
                                    num_timesteps=20, cycles=[(15, 74, 100)],
                                    team_stems=["aaaa1111", "bbbb1111"]), TEAMSETS)
    doc = brg.build_report([a])
    assert doc["rounds"][0]["unassigned"][0]["run"] == "a"
    assert doc["rounds"][0]["rows"][0]["archetype"] is None


def test_bad_stat_refuses(tmp_path):
    with pytest.raises(brg.BestResponseGapError, match="pooled"):
        brg.build_report(_two_rounds(tmp_path), stat="median")


def test_default_teamsets_file_is_committed_and_loads():
    sets = brg.load_teamsets()
    assert set(sets) == {"offense", "balance", "stall"}
    for name, block in sets.items():
        assert len(block["hashes"]) == 5, name
    assert os.path.isfile(str(brg.DEFAULT_TEAMSETS))


def test_malformed_teamsets_refuse(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"offense": {"anchor": "x"}}))
    with pytest.raises(RunReadError, match="hashes"):
        brg.load_teamsets(str(bad))


# ------------------------------------------------------------------ the CLI

def test_cli_end_to_end_on_the_fixture(tmp_path, capsys):
    from main import best_response_gap as cli
    runs = []
    for step, fork, end, tag, arch, w in ((75_000_000, 75_000_000, 83_000_000, "gen1",
                                           "aaaa1111", 74),
                                          (75_000_000, 75_000_000, 83_000_000, "gen1",
                                           "bbbb1111", 72),
                                          (95_000_000, 95_000_000, 103_000_000, "gen2",
                                           "aaaa1111", 66),
                                          (95_000_000, 95_000_000, 103_000_000, "gen2",
                                           "bbbb1111", 46)):
        runs.append(make_run(tmp_path, f"{tag}_{arch}", target_run=tag, target_step=step,
                             fork_step=fork, num_timesteps=end,
                             cycles=[(end - 1_000_000, w, 100)], team_stems=[arch]))
    out = str(tmp_path / "out.json")
    rc = cli.main([*runs, "--teamsets", _teamsets_file(tmp_path), "--json", out, "--draws", "2000"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "THE GAP FELL" in printed
    assert "greedy-vs-greedy" in printed
    doc = json.load(open(out))
    assert doc["deltas"][0]["mean_delta"] == pytest.approx(-0.17)
    assert doc["_meta"]["tool"] == "main.best_response_gap"


def test_a_node_impl_is_refused_with_its_reason_on_the_cli_and_the_library(tmp_path, capsys):
    """Revert-proof: `--impl node` (the Node bridge is deleted) exits 2 naming the reason BEFORE any run is read,
    with or without `--play`; `rust` passes the check; the library entry refuses the same way."""
    from agents.training import best_response_gap as engine_mod
    from main import best_response_gap as cli
    for extra in ([], ["--play", "4"], ["--check"]):
        assert cli.main(["no_such_run", "--impl", "node", *extra]) == 2
        err = capsys.readouterr().err
        assert "node_impl_deleted" in err and "DELETED" in err and "unmatched" not in err
    engine_mod.refuse_node_impl("rust")
    with pytest.raises(engine_mod.NodeImplDeletedError, match="DELETED"):
        engine_mod.refuse_node_impl("node")
    with pytest.raises(engine_mod.NodeImplDeletedError):
        engine_mod.play_head_to_head(None, games=1, impl="node")        # refused before the run is touched


def test_cli_exits_2_on_a_refusal(tmp_path, capsys):
    from main import best_response_gap as cli
    a = make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 74, 100)], team_stems=["aaaa1111"], lr=2.5e-4)
    b = make_run(tmp_path, "b", target_run="g2", target_step=30, fork_step=30, num_timesteps=40,
                 cycles=[(35, 66, 100)], team_stems=["bbbb1111"], lr=5.5e-5)
    rc = cli.main([a, b, "--teamsets", _teamsets_file(tmp_path), "--no-json"])
    assert rc == 2
    assert "unmatched_dose" in capsys.readouterr().err


def test_cli_check_mode_plays_and_writes_nothing(tmp_path):
    from main import best_response_gap as cli
    d = make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 74, 100)], team_stems=["aaaa1111"])
    ts = _teamsets_file(tmp_path)
    before = set(os.listdir(tmp_path))
    assert cli.main([d, "--teamsets", ts, "--check", "--quiet"]) == 0
    assert set(os.listdir(tmp_path)) == before


def test_cli_rounds_parse_error(tmp_path):
    from main import best_response_gap as cli
    with pytest.raises(brg.BestResponseGapError, match="NAME=ROUND"):
        cli.parse_rounds(["gen2"])
    with pytest.raises(brg.BestResponseGapError, match="not an integer"):
        cli.parse_rounds(["gen2=late"])


def test_play_refuses_a_run_with_no_pinned_teams(tmp_path):
    d = make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 74, 100)], team_stems=["aaaa1111"])
    run = brg.read_exploiter(d, TEAMSETS)
    run.teams = []
    with pytest.raises(brg.BestResponseGapError, match="NO pinned trainee teams"):
        brg.play_head_to_head(run, games=4)


def test_play_refuses_when_the_recorded_target_file_is_gone(tmp_path):
    d = make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 74, 100)], team_stems=["aaaa1111"])
    run = brg.read_exploiter(d, TEAMSETS)
    with pytest.raises(brg.BestResponseGapError, match="not on disk"):
        brg.play_head_to_head(run, games=4)


def test_play_refuses_nonpositive_games(tmp_path):
    d = make_run(tmp_path, "a", target_run="g1", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 74, 100)], team_stems=["aaaa1111"])
    with pytest.raises(brg.BestResponseGapError, match="must be positive"):
        brg.play_head_to_head(brg.read_exploiter(d, TEAMSETS), games=0)


# ------------------------------------------------------------------ REPLICATES (finding F3)
#
# Population-loop round 1 has two offense exploiters of ONE target: arm A and its seed-1002 twin
# A2. Until 2026-09-23 the round-over-round delta was keyed on archetype in a dict comprehension,
# so the later-sorted run silently REPLACED the other (demonstrated in
# designs/research_state/measurements/population_loop_r1_2026-09-23/validation/
# brgap_standin_same_round_collapse.txt). Each test below fails on that code.

def _replicate_fixture(tmp_path, *, a2_wins=70, a2_lr=2.5e-4, a2_stems=("aaaa1111",),
                       a2_target=("gen1", 75_000_000)):
    """Round 1: ``ai_A`` (64/100) and ``ai_A2`` of the SAME target; round 2: one reader."""
    a = make_run(tmp_path, "ai_A", target_run="gen1", target_step=75_000_000,
                 fork_step=75_000_000, num_timesteps=83_000_000,
                 cycles=[(82_000_000, 64, 100)], team_stems=["aaaa1111"])
    a2 = make_run(tmp_path, "ai_A2", target_run=a2_target[0], target_step=a2_target[1],
                  fork_step=a2_target[1], num_timesteps=a2_target[1] + 8_000_000,
                  cycles=[(a2_target[1] + 7_000_000, a2_wins, 100)],
                  team_stems=list(a2_stems), lr=a2_lr)
    rd = make_run(tmp_path, "gen2_reader", target_run="gen2", target_step=95_000_000,
                  fork_step=95_000_000, num_timesteps=103_000_000,
                  cycles=[(102_000_000, 66, 100)], team_stems=["aaaa1111"])
    return [a, a2, rd]


def test_same_target_same_archetype_exploiters_are_pooled_replicates_not_collapsed(tmp_path):
    runs = [brg.read_exploiter(d, TEAMSETS) for d in _replicate_fixture(tmp_path)]
    doc = brg.build_report(runs, stat="pooled", draws=2000)
    r1 = doc["rounds"][0]
    # both replicates keep their own row, labelled
    reps = {row["run"]: row.get("replicate") for row in r1["rows"]}
    assert reps == {"ai_A": "1/2", "ai_A2": "2/2"}
    # ... and the round gains ONE pooled row: 64 + 70 over 100 + 100
    assert len(r1["pooled"]) == 1
    pooled = r1["pooled"][0]
    assert (pooled["wins"], pooled["games"]) == (134, 200)
    assert pooled["replicates"] == ["ai_A", "ai_A2"]
    assert pooled["gap"] == pytest.approx(0.17)
    # the delta reads the POOLED cell — not A2's +0.20 (the old silent winner), nor A's +0.14
    off = doc["deltas"][0]["per_archetype"][0]
    assert off["archetype"] == "offense"
    assert off["gap_earlier"] == pytest.approx(0.17)
    assert off["delta"] == pytest.approx(0.66 - 0.67)
    assert off["runs_earlier"] == ["ai_A", "ai_A2"] and off["runs_later"] == ["gen2_reader"]
    # ... beside a per-replicate delta for EACH replicate
    per = {q["earlier_run"]: q for q in off["per_replicate"]}
    assert set(per) == {"ai_A", "ai_A2"}
    assert per["ai_A"]["delta"] == pytest.approx(0.02)
    assert per["ai_A2"]["delta"] == pytest.approx(-0.04)
    # the between-replicate spread (the design's reader floor) is carried, with its interval
    spread = pooled["replicate_spread"]
    assert (spread["a"], spread["b"]) == ("ai_A", "ai_A2")
    assert spread["delta"] == pytest.approx(0.06) and spread["lo"] < 0 < spread["hi"]
    assert any("2 REPLICATES pooled" in c and "ai_A2" in c for c in doc["caveats"])
    assert not any("DISAGREE" in c for c in doc["caveats"])


def test_replicates_that_disagree_beyond_binomial_noise_are_flagged(tmp_path):
    runs = [brg.read_exploiter(d, TEAMSETS)
            for d in _replicate_fixture(tmp_path, a2_wins=92)]
    doc = brg.build_report(runs, draws=2000)
    spread = doc["rounds"][0]["pooled"][0]["replicate_spread"]
    assert spread["lo"] > 0
    assert any("DISAGREE" in c and "UNDERSTATES" in c for c in doc["caveats"])


def test_same_round_same_archetype_different_targets_refuses_naming_both(tmp_path):
    """A --rounds override can put two DIFFERENT generalists in one round; one archetype cell
    cannot hold both, and pooling them would average two different quantities."""
    runs = [brg.read_exploiter(d, TEAMSETS)
            for d in _replicate_fixture(tmp_path, a2_target=("genX", 76_000_000))]
    rounds = brg.assign_rounds(runs, {"gen1": 1, "genX": 1, "gen2": 2})
    with pytest.raises(brg.ReplicateCollisionError, match="DIFFERENT generalists") as ei:
        brg.build_report(runs, rounds=rounds, draws=500)
    assert "ai_A (target" in str(ei.value) and "ai_A2 (target" in str(ei.value)
    with pytest.raises(brg.ReplicateCollisionError):
        brg.replicate_groups(runs, rounds)


def test_same_target_different_teamset_sizes_are_not_replicates(tmp_path):
    runs = [brg.read_exploiter(d, TEAMSETS)
            for d in _replicate_fixture(tmp_path, a2_stems=("aaaa1111", "aaaa2222"))]
    with pytest.raises(brg.ReplicateCollisionError, match="teamset sizes"):
        brg.build_report(runs, draws=500)


def test_matched_refusals_still_fire_between_replicates(tmp_path):
    """Pooling replicates must not bypass the matched gate: a replicate at a different DOSE is
    refused exactly like a cross-round comparison is."""
    runs = [brg.read_exploiter(d, TEAMSETS)
            for d in _replicate_fixture(tmp_path, a2_lr=5.5e-5)]
    with pytest.raises(UnmatchedDoseError, match="ai_A vs ai_A2"):
        brg.check_matched(runs)
    # and a matched replicate set passes the gate
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    ok = [brg.read_exploiter(d, TEAMSETS) for d in _replicate_fixture(ok_dir)]
    assert brg.check_matched(ok) == []


def test_cli_prints_both_replicates_and_the_pooled_row(tmp_path, capsys):
    from main import best_response_gap as cli
    dirs = _replicate_fixture(tmp_path)
    out = str(tmp_path / "out.json")
    rc = cli.main([*dirs, "--teamsets", _teamsets_file(tmp_path), "--json", out,
                   "--draws", "500"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "offense [rep 1/2]" in printed and "offense [rep 2/2]" in printed
    assert "offense POOLED" in printed
    assert "└ gen2_reader − ai_A " in printed and "└ gen2_reader − ai_A2" in printed
    assert "REPLICATES pooled" in printed
    doc = json.load(open(out))
    assert doc["deltas"][0]["per_archetype"][0]["gap_earlier"] == pytest.approx(0.17)
    md = cli.render_markdown(doc)
    assert "offense POOLED" in md and "`ai_A2`" in md


def test_cli_exits_2_on_a_replicate_collision(tmp_path, capsys):
    from main import best_response_gap as cli
    dirs = _replicate_fixture(tmp_path, a2_target=("genX", 76_000_000))
    argv = [*dirs, "--teamsets", _teamsets_file(tmp_path), "--rounds", "gen1=1", "genX=1",
            "gen2=2"]
    assert cli.main([*argv, "--no-json"]) == 2
    assert "replicate_collision" in capsys.readouterr().err
    assert cli.main([*argv, "--check", "--quiet"]) == 2      # --check reads the same gate


def test_cli_exits_2_on_an_unmatched_replicate(tmp_path, capsys):
    from main import best_response_gap as cli
    dirs = _replicate_fixture(tmp_path, a2_lr=5.5e-5)
    assert cli.main([*dirs, "--teamsets", _teamsets_file(tmp_path), "--no-json"]) == 2
    assert "unmatched_dose" in capsys.readouterr().err


# ------------------------------------------------------------------ siblings (F2)

def _siblings(tmp_path, ctl, trt, *, trt_step=75_000_000):
    """A CONTROL and a TREATMENT generalist at one target step; ``ctl`` / ``trt`` are ``{team_stem: wins}``."""
    runs = []
    for gen, step, cyc in (("ctl", 75_000_000, ctl), ("trt", trt_step, trt)):
        for stem, w in cyc.items():
            runs.append(brg.read_exploiter(make_run(
                tmp_path, f"{gen}_{stem}", target_run=gen, target_step=step, fork_step=step,
                num_timesteps=step + 8_000_000, cycles=[(step + 7_000_000, w, 100)], team_stems=[stem]),
                TEAMSETS))
    return runs


def test_siblings_read_gap_treatment_minus_gap_control_whatever_the_input_order(tmp_path):
    """Revert-proof: the sign follows the NAMES, not the alphabetical / input order of the targets. Here the
    treatment ('trt') sorts AFTER the control, then the roles are swapped and the sign must flip."""
    runs = _siblings(tmp_path, {"aaaa1111": 74, "bbbb1111": 72}, {"aaaa1111": 60, "bbbb1111": 52})
    doc = brg.build_report(runs, siblings=brg.resolve_siblings(runs, "ctl", "trt"), draws=2000)
    sib = doc["siblings"]
    assert doc["deltas"] == [] and sib["n_pairs"] == 2 and sib["basis"] == brg.PAIRED_BOOTSTRAP
    per = {p["archetype"]: p for p in sib["per_archetype"]}
    assert per["offense"]["delta"] == pytest.approx(-0.14) and per["stall"]["delta"] == pytest.approx(-0.20)
    assert per["offense"]["gap_control"] == pytest.approx(0.24) and per["offense"]["gap_treatment"] == pytest.approx(0.10)
    assert sib["mean_delta"] == pytest.approx(-0.17) and sib["hi"] < 0 and "TREATMENT LESS EXPLOITABLE" in sib["verdict"]
    assert sib["control_target"] == "ctl" and sib["treatment_target"] == "trt" and sib["target_step"] == 75_000_000
    swapped = brg.build_report(runs, siblings=brg.resolve_siblings(runs, "trt", "ctl"), draws=2000)["siblings"]
    assert swapped["mean_delta"] == pytest.approx(0.17) and "TREATMENT MORE EXPLOITABLE" in swapped["verdict"]


def test_siblings_accept_exploiter_run_names_and_read_one_archetype_by_the_same_rule(tmp_path):
    runs = _siblings(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 50})
    spec = brg.resolve_siblings(runs, "ctl_aaaa1111", "trt_aaaa1111")
    sib = brg.build_report(runs, siblings=spec, draws=200)["siblings"]
    assert sib["basis"] == brg.SINGLE_ARCHETYPE and "TREATMENT LESS EXPLOITABLE" in sib["verdict"]


def test_siblings_refuse_a_pair_that_is_not_at_one_target_step(tmp_path):
    runs = _siblings(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 50}, trt_step=95_000_000)
    with pytest.raises(brg.SiblingError, match="not at one target step"):
        brg.resolve_siblings(runs, "ctl", "trt")


def test_siblings_refuse_a_third_generalist_an_unknown_name_and_a_self_comparison(tmp_path):
    runs = _siblings(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 50})
    third = brg.read_exploiter(make_run(tmp_path, "oth_aaaa1111", target_run="oth", target_step=75_000_000,
                                        fork_step=75_000_000, num_timesteps=83_000_000,
                                        cycles=[(82_000_000, 60, 100)], team_stems=["aaaa1111"]), TEAMSETS)
    with pytest.raises(brg.SiblingError, match="neither the control nor the treatment"):
        brg.resolve_siblings([*runs, third], "ctl", "trt")
    with pytest.raises(brg.SiblingError, match="matches no exploiter run"):
        brg.resolve_siblings(runs, "ctl", "nope")
    with pytest.raises(brg.SiblingError, match="both"):
        brg.resolve_siblings(runs, "ctl", "ctl")
    with pytest.raises(brg.SiblingError, match="SAME target file"):
        brg.resolve_siblings(runs, "ctl", "ctl_aaaa1111")


def test_siblings_and_rounds_are_not_both_accepted(tmp_path):
    runs = _siblings(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 50})
    spec = brg.resolve_siblings(runs, "ctl", "trt")
    with pytest.raises(brg.BestResponseGapError, match="pass one"):
        brg.build_report(runs, siblings=spec, rounds={"x": 1})


def test_cli_siblings_prints_the_treatment_minus_control_table(tmp_path, capsys):
    from main import best_response_gap as cli
    runs = _siblings(tmp_path, {"aaaa1111": 74, "bbbb1111": 72}, {"aaaa1111": 60, "bbbb1111": 52})
    paths = [r.run_dir for r in runs]
    out = str(tmp_path / "o.json")
    assert cli.main([*paths, "--teamsets", _teamsets_file(tmp_path), "--control", "ctl", "--treatment", "trt",
                     "--json", out, "--draws", "500", "--md", str(tmp_path / "o.md")]) == 0
    printed = capsys.readouterr().out
    assert "SIBLINGS at target step 75,000,000" in printed and "TREATMENT LESS EXPLOITABLE" in printed
    assert "ROUND-OVER-ROUND" not in printed
    assert json.load(open(out))["siblings"]["mean_delta"] == pytest.approx(-0.17)
    assert "Siblings at target step" in (tmp_path / "o.md").read_text()
    # one without the other, rounds together with siblings, and a non-sibling pair all exit 2
    for extra in (["--control", "ctl"], ["--control", "ctl", "--treatment", "trt", "--rounds", "ctl=1"],
                  ["--control", "ctl", "--treatment", "nope"]):
        assert cli.main([*paths, "--teamsets", _teamsets_file(tmp_path), "--no-json", "--quiet", *extra]) == 2
    capsys.readouterr()


def test_cli_prints_a_one_archetype_round_pair_as_a_read_not_unreadable(tmp_path, capsys):
    from main import best_response_gap as cli
    runs = _round_pair(tmp_path, {"aaaa1111": 74}, {"aaaa1111": 46})
    assert cli.main([*[r.run_dir for r in runs], "--teamsets", _teamsets_file(tmp_path), "--no-json",
                     "--draws", "200"]) == 0
    printed = capsys.readouterr().out
    assert "UNREADABLE" not in printed and "Δ, ONE archetype" in printed and "SINGLE-ARCHETYPE READ" in printed


def test_a_runs_repo_relative_team_paths_are_read_under_the_checkout_whatever_the_cwd(tmp_path, monkeypatch):
    """A run records its --trainee-teams as LAUNCHED, repo-relative. The meter (and X71's read through it) checks
    them under this checkout's root (utils.paths.repo_root), not under the CWD, and returns the recorded strings."""
    rel = "data/teams/others/giraffe/0129aa87f1b909ec.txt"
    d = make_run(tmp_path, "rel", target_run="g_rel", target_step=10, fork_step=10, num_timesteps=20,
                 cycles=[(15, 7, 10)], team_stems=["aaaa1111"], extra_cli={"trainee_teams": rel})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert brg.read_exploiter(d, TEAMSETS).teams == [rel]
