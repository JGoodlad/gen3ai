r"""GROW-1's sizing cells: ONE cell per process (the frozen suite's rule), driven by `gpu_cells.sh`.

    python gpu_cells.py update  <out.json> --student "<trainer argv>" --batch B --accum K --epochs 1,2 [--plain-ppo] [--quick]
    python gpu_cells.py collect <out dir>  --student "<trainer argv>" --teacher <zip> [--obs-gap accept] [--quick]
    python gpu_cells.py bound <update|collect>        # the cell's wall bound on the card, in seconds

``update``: the frozen suite's UPDATE cell (`agents.training.gpu_bench_update.run_cell`: the learner's real `train()`
on the fixture rollout, compiled and gated as a launch compiles it) for a STUDENT architecture, in the distillation
phase: the learner holds an `OnlineTeacher` and every fixture rollout carries the two teacher columns, so `train()`
runs the eager tail's fold on the compiled R1's outputs. The columns are the masked-uniform distribution and a win
probability of 0.5: the update's cost and memory do not depend on their values, and no teacher forward runs in an
update (the collector's fill makes it). ``--plain-ppo`` leaves the teacher off: the same student under PPO, the
reference. On the card this cell is also THE CHECK that the fold works on the compiled route: it raises
`TeacherError` if R1's outputs carry no gradient outside the region.

``collect``: the frozen suite's COLLECT cell (the real trainer in process against a 20-snapshot fixture pool) with
`--online-teacher`: T2 with the teacher's own slot group (its capture and parity gate), the fill's pass over every
rollout (`teacher/forward_ms`), env steps per second, the collection's peak memory.

``bound``: a cell's wall bound on the card is the frozen suite's own bound for its phase
(`gpu_bench_suite.PHASE_TIMEOUT_MIN`). A flat 1,500 s killed collect256 twice (2026-12-25 and 2026-12-28, exit 89)
while T2 was still compiling: the teacher's own slot group doubles T2's cold compiles (3 buckets x 2 architectures,
about 3.5 min each), and T2 alone took about 24.5 min of the 25.

Nothing here reads a run's records; the only `models/` file opened is the teacher zip handed on the command line.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


def _save(path: str, res: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(res, indent=1, default=str) + "\n")


def cmd_update(a: argparse.Namespace) -> int:
    import numpy as np
    import torch as th

    from agents.training import gpu_bench_update as GU
    from agents.training import learner_golden as LG
    from agents.training import online_teacher as OT
    from agents.training import update_fit as UF
    from agents.training.gpu_bench_suite import phase_config
    from agents.training.magnet import masked_uniform_logp

    device = "cpu" if a.quick else "cuda"
    cfg = phase_config("update_bf16", a.quick, device, str(Path(a.out).parent))
    cfg.update(name=Path(a.out).stem, argv=a.student, out=a.out, epochs=[int(x) for x in a.epochs.split(",")])
    if not a.quick:
        cfg.update(batch_size=int(a.batch), grad_accum=int(a.accum))
    res: dict = {"cell": cfg["name"], "cfg": cfg, "distill": not a.plain_ppo, "status": "running"}
    if not a.plain_ppo:
        real_build, real_fixture = LG.build_learner, UF.fixture_buffer

        def build(*args, **kw):
            model = real_build(*args, **kw)
            # the teacher object of the phase: its policy is never run by an update (the fill serves it), so the
            # student's own class at fresh weights stands in; the coefficients are the registration's defaults
            import copy
            model._online_teacher = OT.OnlineTeacher(copy.deepcopy(model.policy), path="<cell fixture>", sha256="0" * 64,
                                                     record={}, policy_coef=1.0, value_coef=float(model.vf_coef))
            return model

        def fixture(model):
            b, src = real_fixture(model)
            b.teacher_logp = masked_uniform_logp(th.as_tensor(b.action_masks)).numpy().astype(np.float32)
            b.teacher_value = np.full(b.values.shape, 0.5, dtype=np.float32)
            return b, src + " + masked-uniform teacher columns"
        LG.build_learner, UF.fixture_buffer = build, fixture
    GU.run_cell(cfg, res, lambda: _save(a.out, res))
    _save(a.out, res)
    t = res.get("train", {})
    print(f"[grow1 cell {cfg['name']}] status {res.get('status')} gate {res.get('gate', {}).get('verdict')} "
          f"params {res.get('shape', {}).get('params')} peak {res.get('peak_reserved_mib')} MiB "
          f"s/pass {t.get('marginal_epoch_s')} update_s_est {t.get('update_s_est')}")
    return 0 if res.get("status") in ("ok", "oom") else 1


def cmd_collect(a: argparse.Namespace) -> int:
    from agents.training import gpu_bench_suite as GS
    from agents.training import online_teacher as OT

    device = "cpu" if a.quick else "cuda"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher = a.teacher
    if a.quick and not teacher:
        from main.fresh_checkpoint import save_fresh_checkpoint
        teacher = str(save_fresh_checkpoint(out_dir / "teacher_fixture", seed=7, num_timesteps=1000))
    cfg = GS.phase_config("collect", a.quick, device, str(out_dir))
    cfg["argv"] = a.student
    cfg["extra"] = list(cfg.get("extra", [])) + ["--online-teacher", teacher, "--online-teacher-sha256",
                                                 OT.sha256_file(teacher)] + (
        ["--online-teacher-obs-gap", a.obs_gap] if a.obs_gap else [])
    res: dict = {"cell": "collect_distill", "cfg": cfg, "status": "running"}
    out = cfg["out"]
    rc = GS._collect_phase(cfg, res, lambda: _save(out, res))
    _save(out, res)
    s = res.get("summary", {})
    print(f"[grow1 cell collect] rc {rc} status {res.get('status')} env_steps/s {s.get('env_steps_per_s_median')} "
          f"wall_s {s.get('wall_s_median')} -> {out}")
    return int(rc or 0)


def bound_s(phase: str) -> int:
    """A cell's wall bound on the card (seconds): the frozen suite's bound for the phase it runs."""
    from agents.training import gpu_bench_suite as GS
    if phase not in ("update", "collect"):
        raise ValueError(f"unknown phase {phase!r}")
    return round(60 * GS.phase_timeout_min(phase))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update")
    u.add_argument("out")
    u.add_argument("--student", required=True)
    u.add_argument("--batch", type=int, default=2048)
    u.add_argument("--accum", type=int, default=1)
    u.add_argument("--epochs", default="1,2")
    u.add_argument("--plain-ppo", action="store_true")
    u.add_argument("--quick", action="store_true")
    u.set_defaults(fn=cmd_update)
    c = sub.add_parser("collect")
    c.add_argument("out")
    c.add_argument("--student", required=True)
    c.add_argument("--teacher", default=None)
    c.add_argument("--obs-gap", default=None)
    c.add_argument("--quick", action="store_true")
    c.set_defaults(fn=cmd_collect)
    b = sub.add_parser("bound")
    b.add_argument("phase", choices=("update", "collect"))
    b.set_defaults(fn=lambda a: print(bound_s(a.phase)) or 0)
    a = ap.parse_args(argv)
    if a.cmd == "bound":
        return int(a.fn(a))
    shlex.split(a.student)                         # a malformed argv string fails here, not inside a cell
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
