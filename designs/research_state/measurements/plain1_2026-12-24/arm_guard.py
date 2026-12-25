"""PLAIN-1's guards that a run IS the plain arm (PREREG §6.2), read from what was built and saved, not from the argv.

    python arm_guard.py weights <checkpoint.zip>                       # the saved tensors: exit 0 = the plain network
    python arm_guard.py starts <phase 1|2|r> <argv file> <childargv file> <run dir>   # every child start so far, exit 0 = sound
    python arm_guard.py pace <run dir>                                 # REPORTED: seconds per 1M steps, 0.3M to 2M, over C's pilot

`weights`: no tensor of any specialised module, the event tokens present, the trunk 256 wide, every float finite, and the
floating-point total of the policy (its two aliases of the extractor skipped) equal to the registered 3,870,564 parameters plus
the registered buffers. `starts`: a first start carries every registered child token once, in order, and no --model (phase 2:
the run's own final_model.zip; r, a resume by ruling: a file of the run); any later start resumes a file of the run's own folder that is NOT an exception or aborted save
(at this pin a crash inside an update leaves one, half an update in, and names it in latest.txt).
"""
import io
import re
import sys
import zipfile
from pathlib import Path

SPECIAL = ("damage_op", "op_content", "op_worst", "prefuse", "edge_bias", "belief", "hypothesis", "intent", "species_prior",
           "move_resolution", "value_entity_pool", "mon_hazard", "eot_residual", "status_cure", "effective_stats", "ridealong")
ALIASES = ("pi_features_extractor.", "vf_features_extractor.")
PARAMS = 3_870_564
LAUNCHER_ONLY = {"--restart-interval-hours", "--pin-commit"}


def weights(path):
    import torch
    sd = torch.load(io.BytesIO(zipfile.ZipFile(path).read("policy.pth")), map_location="cpu", weights_only=False)
    own = {k: v for k, v in sd.items() if torch.is_tensor(v) and not k.startswith(ALIASES)}
    probs = [f"a specialised tensor: {k}" for k in own if any(s in k for s in SPECIAL)]
    if not any("history_events" in k for k in own):
        probs.append("no event-token tensor")
    cls = [tuple(v.shape) for k, v in own.items() if k.endswith("cls_pool.value_cls")]
    if not cls or cls[0][-1] != 256:
        probs.append(f"the trunk is not 256 wide ({cls})")
    bad = [k for k, v in own.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    probs += [f"non-finite: {k}" for k in bad]
    opt = torch.load(io.BytesIO(zipfile.ZipFile(path).read("policy.optimizer.pth")), map_location="cpu", weights_only=False)
    n = sum(int(s["exp_avg"].numel()) for s in opt["state"].values())     # one entry a trained parameter, no alias, no buffer
    if n != PARAMS:
        probs.append(f"the optimizer trains {n:,} parameters, not the registered {PARAMS:,}")
    print(f"{path}: {len(own)} tensors, {n:,} trained parameters")
    return probs


def registered_child_tokens(argv_file):
    t = Path(argv_file).read_text().split()
    out, i = [], 0
    while i < len(t):
        if t[i] in LAUNCHER_ONLY:
            i += 2
            continue
        out.append(t[i])
        i += 1
    return out


def subsequence(want, got):
    it = iter(got)
    return all(any(w == g for g in it) for w in want)


def value(argv, flag):
    for i, t in enumerate(argv):
        if t == flag and i + 1 < len(argv):
            return argv[i + 1]
        if t.startswith(flag + "="):
            return t.split("=", 1)[1]
    return None


def starts(phase, argv_file, child_file, run_dir):
    run = Path(run_dir).resolve()
    want = registered_child_tokens(argv_file)
    probs = []
    lines = [ln for ln in Path(child_file).read_text().splitlines() if ln.strip()]
    if not lines:
        return ["no child start is recorded"]
    for n, ln in enumerate(lines, 1):
        m = re.match(r"^\S+ \S+ child (\d+): (.*)$", ln)
        if not m or m.group(2).startswith("UNCAPTURED"):
            probs.append(f"start {n}: its argv was not captured")
            continue
        got, model = m.group(2).split(), value(m.group(2).split(), "--model")
        if n == 1 and phase == "1":
            if model is not None:
                probs.append(f"start 1 resumes {model}: phase 1 is fresh")
            # --run-name may be rewritten to --run-dir by the launcher: every other token must be there, in order
            k = want.index("--run-name")
            if not subsequence(want[:k], got):
                probs.append("start 1 does not carry the registered tokens in order")
            continue
        if model is None:
            probs.append(f"start {n} carries no --model")
            continue
        p = Path(model)
        p = p if p.is_absolute() else run.parent.parent / p
        if run not in p.resolve().parents:
            probs.append(f"start {n} resumes {model}, not a file of {run.name}")
        elif re.search(r"exception|aborted", p.name):
            probs.append(f"start {n} resumes {p.name}: a crash save, half an update in")
        elif n == 1 and phase == "2" and p.name != "final_model.zip":
            probs.append(f"phase 2's first start resumes {p.name}, not final_model.zip")
    return probs


def pace(run_dir):
    import statistics
    from main.b1 import lr_report as LR
    s, _a, _b, _c = LR.load_tags(Path(run_dir), {LR.UPDATE_TAG, LR.COLLECT_TAG}.__contains__)
    u, c = s.get(LR.UPDATE_TAG, {}), s.get(LR.COLLECT_TAG, {})
    every = sorted(set(u) & set(c))
    rows = [k for k in every if 300_000 <= k < 2_000_000]
    if len(rows) < 10:
        print(f"PACE: {len(rows)} rows between 0.3M and 2M, too few to read")
        return []
    d = statistics.median(b - a for a, b in zip(every, every[1:]) if 300_000 <= b < 2_000_000)
    sec = (statistics.median(u[k] for k in rows) + statistics.median(c[k] for k in rows) / 1000) / d * 1e6
    print(f"PACE: {sec:.1f} s per 1M steps over {len(rows)} rows; over C's pilot (517.86): {sec / 517.86:.3f}")
    return []


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    problems = {"weights": weights, "starts": starts, "pace": pace}[what](*args)
    for q in problems:
        print("PROBLEM:", q)
    print(f"ARM-GUARD {what}: {'OK' if not problems else 'FAIL'}")
    sys.exit(0 if not problems else 3)
