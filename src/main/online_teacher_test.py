"""`python -m main.online_teacher`: the three offline reads of a distillation (`gen3_online_teacher_v1`).

* the row scores and the per-game interval against hand values;
* ``status`` and ``handover`` read a run's own points and exit by the registered rules;
* ``agree`` (``slow``, real games on the CPU): a checkpoint read against ITSELF agrees on every decided row with a KL
  and a value distance of 0, on a registered held-out panel, and a sealed panel or a wrong hash is refused.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from agents.training import online_teacher as OT
from main import online_teacher as M


def _logp(rows):
    out = np.full((len(rows), len(rows[0])), -np.inf, dtype=np.float32)
    for i, r in enumerate(rows):
        for j, p in enumerate(r):
            if p > 0:
                out[i, j] = math.log(p)
    return out


def test_the_row_scores_are_the_hand_values():
    mask = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=bool)
    t = _logp([[0.6, 0.3, 0.1], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.2, 0.7, 0.1]])
    s = _logp([[0.5, 0.25, 0.25], [0.9, 0.1, 0.0], [1.0, 0.0, 0.0], [0.6, 0.3, 0.1]])
    rows = M.score_rows(s, np.array([0.5, 0.6, 0.7, 0.8]), t, np.array([0.4, 0.6, 0.9, 0.5]), mask)
    # row 0 decided and agreeing; row 1 a teacher tie; row 2 one legal action; row 3 decided, disagreeing
    assert rows["counted"].tolist() == [1.0, 0.0, 0.0, 1.0] and rows["agree"].tolist() == [1.0, 0.0, 0.0, 0.0]
    want0 = 0.6 * math.log(0.6 / 0.5) + 0.3 * math.log(0.3 / 0.25) + 0.1 * math.log(0.1 / 0.25)
    want1 = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert rows["kl"].tolist() == pytest.approx([want0, want1, 0.0, 0.2 * math.log(0.2 / 0.6) + 0.7 * math.log(0.7 / 0.3)],
                                                abs=1e-6)
    assert rows["verr"].tolist() == pytest.approx([0.1, 0.0, 0.2, 0.3], abs=1e-12)


def test_the_summary_is_a_ratio_over_decided_rows_with_an_interval_over_games():
    rows = dict(agree=np.array([1, 1, 0, 0, 1, 0], dtype=np.float32),
                counted=np.array([1, 1, 1, 0, 1, 1], dtype=np.float32),
                kl=np.array([0.1, 0.1, 0.4, 0.0, 0.2, 0.4]), verr=np.array([0.0, 0.1, 0.2, 0.3, 0.1, 0.5]))
    games = np.array([0, 0, 1, 1, 2, 2])
    r = M.summarise(rows, games, seed=1, draws=400)
    assert (r["games"], r["rows"], r["decided_rows"]) == (3, 6, 5)
    assert r["agree"] == pytest.approx(3 / 5) and r["kl_teacher_student"] == pytest.approx(1.2 / 6)
    assert r["value_abs_err"] == pytest.approx(1.2 / 6)
    lo, hi = r["agree_ci"]
    assert 0.0 <= lo <= r["agree"] <= hi <= 1.0 and hi > lo            # three unlike games: a real interval
    assert M.summarise(rows, games, seed=1, draws=400) == r            # seeded: the same read twice
    one = M.summarise({k: v[:2] for k, v in rows.items()}, games[:2])
    assert one["agree"] == 1.0 and one["agree_ci"] == [None, None]     # one game: a point, no interval
    none = M.summarise({**rows, "counted": np.zeros(6, dtype=np.float32)}, games)
    assert none["agree"] is None and none["decided_rows"] == 0         # nothing decided: no rate, never a 0


def _fake_points(series):
    def points(_run, tag):
        return list(series.get(tag, []))
    return points


def test_status_exits_by_the_registered_plateau_rule(monkeypatch, capsys):
    flat = [(100 * (i + 1), 0.8) for i in range(8)]
    rising = [(100 * (i + 1), 0.1 * (i + 1)) for i in range(8)]
    args = ["status", "/runs/x", "--window-steps", "400", "--min-gain", "0.005", "--cap-steps", "100000"]
    monkeypatch.setattr(M, "_points", _fake_points({OT.TAG_HELDOUT_AGREE: flat}))
    assert M.main(args) == M.EXIT_STOP and "STOP: plateau" in capsys.readouterr().out
    monkeypatch.setattr(M, "_points", _fake_points({OT.TAG_HELDOUT_AGREE: rising}))
    assert M.main(args) == M.EXIT_CONTINUE and "CONTINUE: rising" in capsys.readouterr().out
    monkeypatch.setattr(M, "_points", _fake_points({}))
    assert M.main(args) == M.EXIT_CONTINUE and "no reading" in capsys.readouterr().out
    monkeypatch.setattr(M, "_points", _fake_points({OT.TAG_HELDOUT_AGREE: rising}))
    assert M.main(args[:-1] + ["800"]) == M.EXIT_STOP and "STOP: cap" in capsys.readouterr().out


def test_handover_exits_by_the_calibration_bar_and_pairs_the_two_series_by_step(monkeypatch, capsys):
    s = [(100, 0.30), (200, 0.24), (300, 0.236), (300, 0.234)]          # a launch's last step: two rows, the later wins
    t = [(100, 0.22), (200, 0.23), (300, 0.230)]
    monkeypatch.setattr(M, "_points", _fake_points({OT.TAG_STUDENT_BRIER: s, OT.TAG_TEACHER_BRIER: t}))
    args = ["handover", "/runs/x", "--window-steps", "200", "--max-excess", "0.01"]
    assert M.main(args) == M.EXIT_STOP
    out = capsys.readouterr().out
    assert "PASS: calibrated" in out and "excess 0.0070" in out          # (0.24 + 0.234) / 2 − 0.23
    assert M.main(args[:-1] + ["0.005"]) == M.EXIT_HOLD and "HOLD" in capsys.readouterr().out
    monkeypatch.setattr(M, "_points", _fake_points({OT.TAG_STUDENT_BRIER: s}))
    assert M.main(args) == M.EXIT_HOLD and "no reading" in capsys.readouterr().out


def test_a_sealed_panel_and_an_unknown_panel_are_refused():
    from main import heldout_panels as HP
    assert set(M.DEFAULT_PANELS) <= set(HP.panel_names(held_out_only=True))
    for sealed in HP.SEALED:
        with pytest.raises(HP.PanelSealedError):
            M.panel_packed(sealed)
    with pytest.raises(KeyError):
        M.panel_packed("no_such_panel")


@pytest.mark.slow
@pytest.mark.sim
@pytest.mark.integration
def test_agree_reads_a_checkpoint_against_itself_as_full_agreement_on_a_held_out_panel(tmp_path):
    """Real games on the CPU (the release Rust core): a perturbed fresh checkpoint plays three games on ``forum72``
    and is read as its own teacher. Every decided row agrees, the KL and the value distance are 0 to float rounding,
    and a wrong hash is refused before a game is played."""
    from agents.model.model_version import ModelVersion
    from agents.model.parity_probe import PERTURB_SCALE, perturb_
    from agents.model.snapshot import save_model_snapshot
    from main.fresh_checkpoint import build_fresh_model

    model, args, pk = build_fresh_model(seed=51, num_timesteps=1000)
    perturb_(model.policy, seed=5151, scale=PERTURB_SCALE, keyed=False)
    model.save(str(tmp_path / "final_model"))
    version = ModelVersion.from_layout_and_policy_kwargs(
        pk["features_extractor_kwargs"]["layout"], pk, vf_coef=args.vf_coef,
        move_belief_coef=args.move_belief_coef, spread_belief_coef=args.spread_belief_coef,
        opp_belief_aux_coef=args.opp_belief_aux_coef,
        hp_type_belief_coef=args.hp_type_belief_coef, item_belief_coef=args.item_belief_coef)
    save_model_snapshot(str(tmp_path), version, git_hash="test")
    path = str(tmp_path / "final_model.zip")
    sha = OT.sha256_file(path)
    lines = []
    out = M.agree(path, path, sha, panels=["forum72"], battles=3, seed=3, opponent="self", obs_gap="refuse",
                  emit=lines.append)
    r = out["panels"]["forum72"]
    assert r["teams"] == 72 and r["games"] == 3 and r["rows"] > 30 and 0 < r["decided_rows"] <= r["rows"]
    assert r["agree"] == 1.0 and r["agree_ci"] == [1.0, 1.0]
    # the two loads (a reader's and an inference-only one) of one file agree to float rounding, far inside TIE_EPS
    assert abs(r["kl_teacher_student"]) < 1e-6 and r["value_abs_err"] < 1e-6
    assert out["pooled"] == {k: v for k, v in r.items() if k != "teams"}
    assert out["teacher"]["sha256"] == sha == out["student_sha256"] and len(lines) == 2
    with pytest.raises(OT.TeacherError, match="not the declared"):
        M.agree(path, path, "0" * 64, panels=["forum72"], battles=1, seed=3, opponent="self", obs_gap="refuse")
    assert M.main(["agree", "--student", path, "--teacher", path, "--teacher-sha256", "0" * 64]) == M.EXIT_REFUSED
