r"""GROW-1's teacher and student pair, checked on the CPU (a frozen record of the draft registration; not a tool).

    python designs/research_state/measurements/grow1_2026-12-24/pair_check.py \
        --teacher <zip> --student-argv <a launcher argv file> --rows <npz with obs, mask> [--out <json>]

THE PAIR the orchestrator asked for (2026-12-24): a nominated final (config v161, 128 wide, our full token set) as
the TEACHER, PLAIN-1's registered arm (256 wide, the plain token set) as the STUDENT. It answers, with the real file
and the real config:

1. the load REFUSES the teacher without the observation-semantics consent, naming the markers, and ACCEPTS it with
   `--online-teacher-obs-gap accept`; nothing else of the pair is refused (another width, another token set);
2. an inference service with the student's slot group and the teacher's own slot group (CPU, eager) serves the
   teacher on recorded decision rows: `online_teacher.fill_columns`' two columns equal the teacher's eager reference,
   0.0 on illegal entries, a win probability in [0, 1];
3. where distillation starts: the untrained student's agreement with the teacher and KL(teacher ‖ student) on those
   rows (a fresh policy is uniform over the legal actions, so the KL is log n_legal − H(teacher)).

No game is played and nothing is trained. The rows are decisions a nominated final sampled in self-play at HEAD.
"""
from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student-argv", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--max-rows", type=int, default=1024)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import contextlib
    import io

    import torch as th

    from agents.inference.service import InferenceService, ServiceSpec, SlotGroupSpec
    from agents.inference.service.decision import policy_reference
    from agents.model.snapshot import current_model_version
    from agents.observation.state_encoder import load_mappings
    from agents.training import online_teacher as OT
    from main import checkargs
    from main.fresh_checkpoint import build_fresh_model
    from main.online_teacher import score_rows
    from main.train.config import resolve_config
    from main.train.parser import build_parser

    th.set_num_threads(1)
    parser = build_parser()
    tokens = open(a.student_argv).read().split()
    ns = parser.parse_args(checkargs.forwarded_argv(tokens))
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_config(ns, parser)
    student, _args, _pk = build_fresh_model(seed=int(ns.seed), args=ns)
    version = current_model_version(load_mappings())
    sha = OT.sha256_file(a.teacher)
    out = {"teacher": a.teacher, "teacher_sha256": sha, "student_argv": a.student_argv,
           "student": {"d_model": int(ns.d_model), "trunk_layers": int(ns.trunk_layers),
                       "trunk_precision": str(ns.trunk_precision)}}

    # 1. the refusal, then the consent
    try:
        OT.load_teacher(a.teacher, sha, student_policy=student.policy, current_version=version)
        out["refused_without_consent"] = False
    except OT.TeacherError as exc:
        out["refused_without_consent"] = True
        out["refusal"] = str(exc)
    teacher = OT.load_teacher(a.teacher, sha, student_policy=student.policy, current_version=version,
                              obs_gap="accept")
    rec = teacher.record
    out["teacher_record"] = rec
    out["student"]["parameters"] = OT._n_params(student.policy)
    s_keys, t_keys = set(student.policy.state_dict()), set(teacher.policy.state_dict())
    out["state_dict_keys"] = {"student": len(s_keys), "teacher": len(t_keys), "shared": len(s_keys & t_keys)}

    # 2. the teacher served by its own slot group beside the student's
    with np.load(a.rows) as z:
        obs, mask = z["obs"][: a.max_rows].astype(np.float32), z["mask"][: a.max_rows].astype(bool)
    svc = InferenceService(ServiceSpec(
        groups=(SlotGroupSpec("trainee0", 1, student.policy), SlotGroupSpec("teacher1", 1, teacher.policy)),
        device="cpu", backend="eager", buckets=(8, 64), max_rows_per_flush=256)).startup()
    n = len(obs)
    buf = SimpleNamespace(buffer_size=n, n_envs=1, observations={"observation": obs.reshape(n, 1, -1)},
                          action_masks=mask.reshape(n, 1, -1).astype(np.float32))
    col_logp, col_value = OT.fill_columns(svc, 1, buf)
    col_logp, col_value = col_logp.reshape(n, -1), col_value.reshape(n)
    ref_logp, ref_value = policy_reference(teacher.policy, th.as_tensor(obs), th.as_tensor(mask))
    ref_logp, ref_value = ref_logp.numpy(), ref_value.numpy()
    out["served"] = {
        "rows": int(n), "legal_entries": int(mask.sum()),
        "max_abs_dlogp_vs_eager_reference": float(np.abs(col_logp[mask] - ref_logp[mask]).max()),
        "max_abs_dvalue_vs_eager_reference": float(np.abs(col_value - ref_value).max()),
        "illegal_entries_all_zero": bool((col_logp[~mask] == 0.0).all()),
        "value_min": float(col_value.min()), "value_max": float(col_value.max()),
        "rows_sum_to_one": bool(np.allclose(np.where(mask, np.exp(col_logp.astype(np.float64)), 0.0).sum(-1), 1.0,
                                             atol=1e-5)),
        "slot_groups": [(g.name, int(g.n_slots)) for g in svc.spec.groups],
    }

    # 3. where distillation starts
    s_logp, s_value = policy_reference(student.policy, th.as_tensor(obs), th.as_tensor(mask))
    rows = score_rows(s_logp.numpy(), s_value.numpy(), ref_logp, ref_value, mask)
    decided = float(rows["counted"].sum())
    out["start"] = {"decided_rows": int(decided),
                    "agree": float(rows["agree"].sum() / decided) if decided else None,
                    "kl_teacher_student": float(rows["kl"].mean()),
                    "value_abs_err": float(rows["verr"].mean())}
    text = json.dumps(out, indent=2, sort_keys=True, default=str)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
    ok = (out["refused_without_consent"] and out["served"]["max_abs_dlogp_vs_eager_reference"] < 1e-5
          and out["served"]["max_abs_dvalue_vs_eager_reference"] < 1e-5 and out["served"]["illegal_entries_all_zero"]
          and out["served"]["rows_sum_to_one"] and 0.0 <= out["served"]["value_min"] <= out["served"]["value_max"] <= 1.0)
    print("PAIR CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
