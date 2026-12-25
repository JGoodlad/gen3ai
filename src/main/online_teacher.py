r"""THE ONLINE TEACHER's offline meters (`gen3_online_teacher_v1`, GROW-1 stage A): the three reads that decide when a
distillation stops and whether its checkpoint may be handed to PPO. `agents.training.online_teacher` owns the rules;
this module reads a run's own records and plays the held-out games. `designs/training/online_teacher.md` §8.

    python -m main.online_teacher status   <run dir> --window-steps W --min-gain G --cap-steps C
    python -m main.online_teacher handover <run dir> --window-steps W --max-excess E
    python -m main.online_teacher agree --student <zip> --teacher <zip> --teacher-sha256 <hex> \
           [--panels forum72,heldout72_hpfix,p72] [--battles 24] [--seed 0] [--opponent self|bot] \
           [--obs-gap accept] [--out <json>]

* ``status``: the registered plateau rule (`online_teacher.stop_measure`) on the run's own ``teacher/heldout_agree``
  points. Exit 0 = STOP (plateau or cap), 10 = CONTINUE.
* ``handover``: is the student's critic fit to drive PPO (`online_teacher.handover_check`): its Brier on the real
  outcomes of its own games against the teacher's Brier on the same rows. Exit 0 = PASS, 11 = HOLD.
* ``agree``: agreement with the teacher on HELD-OUT teams. The student plays its own sampled games on each named panel
  (teams neither network trained on; against itself, or against the seeded Rust bot); on every decision the student
  made, both networks are read on the same observation and mask. Per panel and pooled: top-1 agreement over the
  decided rows (`online_teacher.agreement_rows`' rule: two or more legal actions and a teacher top-2 gap of at least
  `TIE_EPS`), the mean KL(teacher ‖ student) and the mean distance between the two win probabilities, each with a
  95 % interval resampled over GAMES. CPU only; it prints a table and writes the JSON when asked. A sealed panel is
  refused. Agreement is a description of the copy, not of strength: the cross decides the hand-over.

Exit 2 on a bad argument or a refused file (`TeacherError`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EXIT_STOP, EXIT_CONTINUE, EXIT_HOLD, EXIT_REFUSED = 0, 10, 11, 2
DEFAULT_PANELS = ("forum72", "heldout72_hpfix", "p72")


# ----------------------------------------------------------------------------------------------- a run's own points
def _points(run_dir: Path, tag: str) -> List[Tuple[int, float]]:
    """The run's OWN ``(step, value)`` points of ``tag`` (`run_ref.scalar_events`: an inherited prefix cut, a
    re-trained range superseded). A launch's last step carries two rows of a tag (two updates); both are kept, as
    two readings at one step."""
    from main.ops.run_ref import scalar_events
    events = scalar_events(run_dir, [tag]).get(tag, [])
    return [(int(e.step), float(e.value)) for e in events]


def _last_per_step(points: Sequence[Tuple[int, float]]) -> List[Tuple[int, float]]:
    """One reading per step (the later row wins): the hand-over check pairs two series step by step."""
    return sorted(dict(points).items())


def cmd_status(a: argparse.Namespace) -> int:
    from agents.training import online_teacher as OT
    pts = _points(Path(a.run), OT.TAG_HELDOUT_AGREE)
    v = OT.stop_measure(pts, window_steps=a.window_steps, min_gain=a.min_gain, cap_steps=a.cap_steps)
    last = pts[-1][0] if pts else None
    print(f"[online-teacher status] {a.run}: {len(pts)} readings of {OT.TAG_HELDOUT_AGREE}, last at step {last}")
    print(f"  window {a.window_steps:,} steps, bar {a.min_gain:g}, cap {a.cap_steps:,}")
    print(f"  recent {_fmt(v.recent)}  earlier {_fmt(v.earlier)}  gain {_fmt(v.gain)}")
    print(f"  {'STOP' if v.stop else 'CONTINUE'}: {v.reason}")
    return EXIT_STOP if v.stop else EXIT_CONTINUE


def cmd_handover(a: argparse.Namespace) -> int:
    from agents.training import online_teacher as OT
    s = _last_per_step(_points(Path(a.run), OT.TAG_STUDENT_BRIER))
    t = _last_per_step(_points(Path(a.run), OT.TAG_TEACHER_BRIER))
    v = OT.handover_check(s, t, window_steps=a.window_steps, max_excess=a.max_excess)
    print(f"[online-teacher handover] {a.run}: {len(s)} / {len(t)} readings of the student's / the teacher's Brier "
          f"on the real outcomes of the student's games")
    print(f"  window {a.window_steps:,} steps, bar: excess <= {a.max_excess:g}")
    print(f"  student {_fmt(v.student_brier)}  teacher {_fmt(v.teacher_brier)}  excess {_fmt(v.excess)}")
    print(f"  {'PASS' if v.ok else 'HOLD'}: {v.reason}")
    return EXIT_STOP if v.ok else EXIT_HOLD


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


# ----------------------------------------------------------------------------------------------- held-out agreement
def panel_packed(name: str) -> List[str]:
    """A registered panel's teams as packed strings (the training teambuilder's packing). A sealed panel is refused;
    a team that fails validation is refused (the panel would not be the registered one)."""
    from main import heldout_panels as HP
    from utils.teambuilder import Gen3Teambuilder

    HP.check_unsealed(name)
    texts = [text for _label, text in HP.panel_team_texts(name)]
    packed = list(Gen3Teambuilder(texts).packed_teams)
    if len(packed) != len(texts):
        raise ValueError(f"panel {name}: {len(texts) - len(packed)} of its {len(texts)} teams failed validation")
    return packed


def _outputs(policy: Any, obs: np.ndarray, mask: np.ndarray, chunk: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """``(logp [n, A] float32 with −inf on illegal entries, value [n])``: the policy's eager function
    (`decision.policy_reference`, what an inference slot serves), in chunks."""
    import torch as th

    from agents.inference.service.decision import policy_reference
    lps, vs = [], []
    for s in range(0, len(obs), chunk):
        lp, v = policy_reference(policy, th.as_tensor(obs[s:s + chunk]), th.as_tensor(mask[s:s + chunk]))
        lps.append(lp.numpy())
        vs.append(v.numpy())
    return np.concatenate(lps, 0), np.concatenate(vs, 0)


def score_rows(s_logp: np.ndarray, s_value: np.ndarray, t_logp: np.ndarray, t_value: np.ndarray,
               mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Per row: ``agree`` and ``counted`` (`online_teacher.agreement_rows`), ``kl`` = KL(teacher ‖ student) over
    legal actions, ``verr`` = |p_S − p_T|. Pure numpy/torch on the two networks' outputs."""
    import torch as th

    from agents.training import online_teacher as OT
    m = th.as_tensor(mask)
    sl = th.where(m, th.as_tensor(s_logp), th.zeros(()))
    tl = th.where(m, th.as_tensor(t_logp), th.zeros(()))
    agree, counted = OT.agreement_rows(sl, m, tl)
    kl = OT.forward_kl_rows(sl, m, tl)
    return dict(agree=agree.numpy(), counted=counted.numpy(), kl=kl.numpy().astype(np.float64),
                verr=np.abs(np.asarray(s_value, dtype=np.float64) - np.asarray(t_value, dtype=np.float64)))


def summarise(rows: Dict[str, np.ndarray], games: np.ndarray, *, seed: int = 7, draws: int = 2000) -> Dict[str, Any]:
    """One panel's (or the pool's) numbers with a 95 % interval resampled over GAMES (decisions of one game share a
    board and a dice stream). Agreement is a ratio of sums, resampled as one."""
    rng = np.random.default_rng(seed)
    ids = np.unique(games)
    per = {g: np.flatnonzero(games == g) for g in ids}
    a_g = np.array([rows["agree"][per[g]].sum() for g in ids])
    c_g = np.array([rows["counted"][per[g]].sum() for g in ids])
    k_g = np.array([rows["kl"][per[g]].sum() for g in ids])
    v_g = np.array([rows["verr"][per[g]].sum() for g in ids])
    n_g = np.array([len(per[g]) for g in ids], dtype=np.float64)

    def ci(num: np.ndarray, den: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if den.sum() <= 0:
            return None, None, None
        point = float(num.sum() / den.sum())
        if len(ids) < 2:
            return point, None, None
        pick = rng.integers(0, len(ids), size=(draws, len(ids)))
        d = den[pick].sum(1)
        vals = num[pick].sum(1)[d > 0] / d[d > 0]
        return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    agree, kl, verr = ci(a_g, c_g), ci(k_g, n_g), ci(v_g, n_g)
    return {"games": int(len(ids)), "rows": int(n_g.sum()), "decided_rows": int(c_g.sum()),
            "agree": agree[0], "agree_ci": [agree[1], agree[2]],
            "kl_teacher_student": kl[0], "kl_ci": [kl[1], kl[2]],
            "value_abs_err": verr[0], "value_abs_err_ci": [verr[1], verr[2]]}


def play_panel(student: Any, teams: Sequence[str], *, battles: int, seed: int, opponent: str
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The student's own SAMPLED games on ``teams``: ``(obs, mask, game index)`` of every decision p1 made.
    ``opponent``: ``self`` (the student on both seats) or ``bot`` (the episode-seeded Rust bot)."""
    import torch as th

    from utils.rust_env.fixture_battles import play_rows
    rng = np.random.default_rng(seed)

    def policy(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        lp, _v = _outputs(student, obs.astype(np.float32), mask.astype(bool))
        p = np.exp(lp.astype(np.float64))
        p = p / p.sum(-1, keepdims=True)
        return np.array([int(rng.choice(len(row), p=row)) for row in p], dtype=np.int64)
    with th.no_grad():
        games = play_rows(int(battles), seed=int(seed), policy=policy, self_play=(opponent == "self"),
                          teams=list(teams), n_envs=2)
    obs = np.concatenate([g[0] for g in games], 0).astype(np.float32)
    mask = np.concatenate([g[1] for g in games], 0).astype(bool)
    gid = np.concatenate([np.full(len(g[0]), i, dtype=np.int64) for i, g in enumerate(games)])
    return obs, mask, gid


def agree(student_zip: str, teacher_zip: str, teacher_sha256: str, *, panels: Sequence[str], battles: int,
          seed: int, opponent: str, obs_gap: str, emit=print) -> Dict[str, Any]:
    """The whole read (module docstring). The teacher is loaded through `online_teacher.load_teacher`, so every
    refusal a launch makes (hash, spaces, reveal mode, critic, an unconsented semantics gap) is made here too."""
    from agents.model.snapshot import current_model_version, historical_load_kwargs, load_checkpoint_strict
    from agents.observation.state_encoder import load_mappings
    from agents.training import online_teacher as OT

    student = load_checkpoint_strict(student_zip, device="cpu",
                                     custom_objects=historical_load_kwargs(student_zip).get("custom_objects"))
    teacher = OT.load_teacher(teacher_zip, teacher_sha256, student_policy=student.policy,
                              current_version=current_model_version(load_mappings()), obs_gap=obs_gap)
    out: Dict[str, Any] = {"schema": "gen3_online_teacher_agree_v1", "student": str(student_zip),
                           "student_sha256": OT.sha256_file(student_zip), "teacher": teacher.record,
                           "battles_per_panel": int(battles), "seed": int(seed), "opponent": opponent,
                           "tie_eps": OT.TIE_EPS, "panels": {}}
    pooled: List[Dict[str, np.ndarray]] = []
    pooled_games: List[np.ndarray] = []
    offset = 0
    for k, name in enumerate(panels):
        teams = panel_packed(name)
        obs, mask, gid = play_panel(student.policy, teams, battles=battles, seed=seed + 1000 * k, opponent=opponent)
        s_lp, s_v = _outputs(student.policy, obs, mask)
        t_lp, t_v = _outputs(teacher.policy, obs, mask)
        rows = score_rows(s_lp, s_v, t_lp, t_v, mask)
        out["panels"][name] = {"teams": len(teams), **summarise(rows, gid)}
        pooled.append(rows)
        pooled_games.append(gid + offset)
        offset += int(gid.max()) + 1 if len(gid) else 0
        r = out["panels"][name]
        emit(f"  {name:<18} games {r['games']:>4}  rows {r['rows']:>6}  decided {r['decided_rows']:>6}  agree "
             f"{_pct(r['agree'])} [{_pct(r['agree_ci'][0])}, {_pct(r['agree_ci'][1])}]  KL {_fmt(r['kl_teacher_student'])}"
             f"  |dV| {_fmt(r['value_abs_err'])}")
    if pooled:
        allrows = {k: np.concatenate([p[k] for p in pooled]) for k in pooled[0]}
        out["pooled"] = summarise(allrows, np.concatenate(pooled_games))
        r = out["pooled"]
        emit(f"  {'POOLED':<18} games {r['games']:>4}  rows {r['rows']:>6}  decided {r['decided_rows']:>6}  agree "
             f"{_pct(r['agree'])} [{_pct(r['agree_ci'][0])}, {_pct(r['agree_ci'][1])}]  KL {_fmt(r['kl_teacher_student'])}"
             f"  |dV| {_fmt(r['value_abs_err'])}")
    return out


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100.0 * x:.2f}%"


def cmd_agree(a: argparse.Namespace) -> int:
    panels = [p.strip() for p in str(a.panels).split(",") if p.strip()]
    print(f"[online-teacher agree] student {a.student}\n  teacher {a.teacher}\n  panels {panels}, {a.battles} games "
          f"each, the student's sampled play against {'itself' if a.opponent == 'self' else 'the Rust bot'}, seed "
          f"{a.seed}")
    out = agree(a.student, a.teacher, a.teacher_sha256, panels=panels, battles=a.battles, seed=a.seed,
                opponent=a.opponent, obs_gap=a.obs_gap)
    if a.out:
        from utils.atomic_io import atomic_write
        atomic_write(a.out, lambda tmp: Path(tmp).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n"))
        print(f"  wrote {a.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m main.online_teacher", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="the registered plateau rule on a run's held-out agreement")
    st.add_argument("run")
    st.add_argument("--window-steps", type=int, required=True)
    st.add_argument("--min-gain", type=float, required=True)
    st.add_argument("--cap-steps", type=int, required=True)
    st.set_defaults(fn=cmd_status)
    ho = sub.add_parser("handover", help="the critic's calibration check before PPO takes the checkpoint")
    ho.add_argument("run")
    ho.add_argument("--window-steps", type=int, required=True)
    ho.add_argument("--max-excess", type=float, required=True)
    ho.set_defaults(fn=cmd_handover)
    ag = sub.add_parser("agree", help="agreement with the teacher on held-out panels, on the student's own games")
    ag.add_argument("--student", required=True)
    ag.add_argument("--teacher", required=True)
    ag.add_argument("--teacher-sha256", required=True)
    ag.add_argument("--panels", default=",".join(DEFAULT_PANELS))
    ag.add_argument("--battles", type=int, default=24)
    ag.add_argument("--seed", type=int, default=0)
    ag.add_argument("--opponent", choices=["self", "bot"], default="self")
    ag.add_argument("--obs-gap", choices=["refuse", "accept"], default="refuse")
    ag.add_argument("--out", default=None)
    ag.set_defaults(fn=cmd_agree)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    from agents.training.online_teacher import TeacherError
    a = build_parser().parse_args(argv)
    try:
        return int(a.fn(a))
    except TeacherError as exc:
        print(f"[online-teacher] REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
