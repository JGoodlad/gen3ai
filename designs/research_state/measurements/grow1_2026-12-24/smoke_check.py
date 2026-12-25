"""GROW-1's CPU smoke, read from its records (DRAFT registration §9):
    python smoke_check.py [<smoke dir>] > smoke.log ; exit 0 iff all hold.
No win or evaluation figure is read, and no score of the play step."""
import json
import re
import sys
from pathlib import Path

from agents.training import magnet as M
from agents.training import online_teacher as OT
from main.ops.run_ref import scalar_events

W = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache/gen3ai/grow1_smoke")
A, B = (W / "models" / f"rb_grow1smoke_{x}" for x in ("a", "b"))
TEACHER, SHA_LISTED = (W / "teacher.txt").read_text().split()
ANNEAL = 14000
bad = []


def hold(ok, what):
    print(("ok      " if ok else "PROBLEM ") + what)
    if not ok:
        bad.append(what)


def series(run, tag, inherited=False):
    return [(int(e.step), float(e.value)) for e in scalar_events(run, [tag], include_inherited=inherited).get(tag, [])]


def log(name):
    p = W / "logs" / name
    return p.read_text(errors="replace") if p.exists() else ""


status = (W / "smoke.status").read_text()
sha = OT.sha256_file(TEACHER)
hold(sha == SHA_LISTED, f"the teacher file still hashes to what the driver gave the runs ({TEACHER})")

# ---------------------------------------------------------------- stage A: distillation
md = json.loads((A / "metadata.json").read_text())
cfg = json.loads((A / "model_config.json").read_text())
lin = md["lineage"]
hold(md["num_timesteps"] >= 28000, f"stage A reached step {md['num_timesteps']:,} over a SIGKILL, a restart and an extension")
hold(lin["role"] == "fresh" and lin.get("fork_parent") is None, "stage A's lineage: role fresh, no fork parent")
rec = lin.get("online_teacher") or {}
hold(len(lin.get("teachers") or []) == 1 and lin["teachers"][0].get("sha256") == sha and rec.get("sha256") == sha,
     f"its lineage names the teacher by file and bytes (sha256 {sha[:16]}…)")
hold(rec.get("parameters") and rec.get("student_parameters") and rec["student_parameters"] != rec["parameters"],
     f"teacher {rec.get('parameters'):,} parameters, student {rec.get('student_parameters'):,}: two architectures")
hold(rec.get("d_model") == 128 and (cfg.get("d_model"), cfg.get("damage_op")) == (256, False),
     "the teacher is 128 wide (our design); the student is 256 wide and plain")
gap = rec.get("obs_semantics_gap") or {}
hold(gap.get("trained") == 151 and gap.get("current") == 168 and len(gap.get("changes") or []) == 6 and rec.get("config_version") == 161,
     "the lineage records the accepted semantics gap: trained at marker 151 (config v161), read at 168, six markers named")
hold(rec.get("served_precision") == "fp32" and rec.get("student_trunk_precision") in ("bf16", "fp32"),
     f"precisions recorded: the teacher served {rec.get('served_precision')}, the student trains at {rec.get('student_trunk_precision')}")
cli = md["cli_args"]
hold(cli.get("online_teacher") == TEACHER and cli.get("online_teacher_sha256") == sha
     and cli.get("online_teacher_obs_gap") == "accept",
     "the last process of stage A (the restart) still held the teacher flags")
child = (W / "logs/restart.childargv.txt").read_text().split("\n")
hold("--online-teacher" in child and "--online-teacher-sha256" in child and "--model" in child,
     "the launcher's restart argv carries --model and the run's own teacher flags")
first, restart = log("distill.log"), log("restart.log")
hold("injected SIGKILL at update 3" in first, "stage A's first process was SIGKILLed at its 3rd update")
hold(first.count("[TEACHER] --online-teacher") == 1 and restart.count("[TEACHER] --online-teacher") == 1,
     "both processes of stage A printed the [TEACHER] line (the restart re-read and re-hashed the file)")
hold("TEACHER slot" in first and "TEACHER slot" in restart and "MAGNET slot" not in first + restart,
     "both declared T2's teacher slot and no magnet slot")
kl = series(A, OT.TAG_HELDOUT_KL)
agree = series(A, OT.TAG_HELDOUT_AGREE)
verr = series(A, OT.TAG_VALUE_ABS_ERR)
hold(len(kl) >= 3 and len(agree) >= 3, f"teacher/heldout_kl has {len(kl)} points, teacher/heldout_agree {len(agree)}")
start = json.loads((Path(__file__).resolve().parent / "pair_check.json").read_text())["start"]
if len(kl) >= 3:
    # a 28,000-step smoke shows the DIRECTION, not a rate: each point is one rollout of new games (about 4,100 rows)
    late_kl = sum(v for _s, v in kl[-2:]) / 2.0
    hold(all(v < start["kl_teacher_student"] for _s, v in kl) and late_kl < kl[0][1] - 0.05,
         f"THE KL FALLS: first-pass KL(teacher ‖ student), untrained {start['kl_teacher_student']:.3f} nats (pair check) "
         f"-> {kl[0][1]:.3f} at step {kl[0][0]:,} -> {late_kl:.3f} over the last two readings "
         f"(every point: {[float(f'{v:.4g}') for _s, v in kl]})")
    late_agree = sum(v for _s, v in agree[-2:]) / 2.0
    hold(late_agree > agree[0][1] > start["agree"],
         f"first-pass agreement rises: untrained {start['agree']:.3f} -> {agree[0][1]:.3f} -> {late_agree:.3f} over the "
         f"last two readings (every point: {[round(v, 3) for _s, v in agree]})")
    late_verr = sum(v for _s, v in verr[-2:]) / 2.0
    hold(late_verr < verr[0][1] < start["value_abs_err"] + 0.1,
         f"the critic closes on the teacher's win probability: {verr[0][1]:.4f} -> {late_verr:.4f} "
         f"(every point: {[round(v, 3) for _s, v in verr]})")
for tag in (OT.TAG_POLICY_KL, OT.TAG_VALUE_KL, OT.TAG_HELDOUT_ROWS, OT.TAG_FORWARD_MS):
    hold(len(series(A, tag)) >= 3, f"{tag} is logged ({len(series(A, tag))} points)")
hold(len(series(A, OT.TAG_STUDENT_BRIER)) == len(series(A, OT.TAG_TEACHER_BRIER)) >= 1,
     "the student's and the teacher's Brier on real outcomes are logged on the same updates")
hold(len(series(A, "train/policy_gradient_loss")) >= 3 and not series(A, M.TAG_KL),
     "PPO's own scalars are still scored in stage A, and no magnet scalar exists")
hold(len(series(A, "rust_env/games_ended")) >= 3, "stage A played its own games (rust_env/games_ended)")
hold("status: exit" in status and "handover: exit" in status and "agree: exit 0" in status,
     "the three offline reads ran on stage A (status, handover, agree)")
extend = log("extend.log")
hold("extend: exit 0" in status and "online_teacher='" in extend and "from metadata.json:cli_args" in extend
     and extend.count("[TEACHER] --online-teacher") == 1,
     "the extension typed no lever flag: the teacher's flags came back from the run's own record and it kept distilling")
ag = json.loads((W / "agree.json").read_text())
p = ag["panels"]["forum72"]
hold(p["games"] == 2 and p["rows"] > 20 and ag["teacher"]["sha256"] == sha,
     f"agree on forum72: {p['games']} games, {p['rows']} decisions of the student, {p['decided_rows']} decided")

# ---------------------------------------------------------------- stage B: the hand-over
mdb = json.loads((B / "metadata.json").read_text())
linb = mdb["lineage"]
hold(mdb["num_timesteps"] >= 40000, f"stage B reached step {mdb['num_timesteps']:,} over a crash save, a restart and an extension")
fp = linb.get("fork_parent") or {}
hold(linb["role"] == "fork" and fp.get("run_name") == "rb_grow1smoke_a" and len(str(fp.get("sha256"))) == 64
     and int(fp.get("num_timesteps") or 0) == int(linb["fork_step"]) and 16000 <= int(linb["fork_step"]) < 20000,
     f"stage B's lineage: a fork of stage A's final as it stood at step {int(linb['fork_step']):,} (its recorded "
     f"sha256 is that file's; stage A's later extension replaced the file)")
hold(not linb.get("online_teacher") and not (linb.get("teachers") or []),
     "stage B recorded NO teacher: the fork did not inherit the flag")
clib = mdb["cli_args"]
hold(not clib.get("online_teacher") and not clib.get("online_teacher_sha256"), "its cli_args hold no teacher flag")
hold(clib.get("magnet_kl_coef") == 1.0 and clib.get("magnet_anneal_steps") == ANNEAL,
     f"its last process (the extension, which typed neither) still held --magnet-kl-coef 1 --magnet-anneal-steps {ANNEAL}")
anchor, crashres, plain = log("anchor.log"), log("crashres.log"), log("plain.log")
hold("[TEACHER]" not in anchor + crashres + plain and "TEACHER slot" not in anchor + crashres + plain,
     "no process of stage B loaded a teacher or declared its slot")
hold("injected leak stop after update 2" in anchor and "anchor: exit 6" in status,
     "stage B's first process stopped by the leak guard after its 2nd update, exit 6, its crash save committed")
fork_step = int(linb["fork_step"])
m = re.search(r"The anchor: the loaded weights of .*?final_model\.zip, set at step ([\d,]+)", anchor)
hold(bool(m) and int(m.group(1).replace(",", "")) == fork_step and "now 1.000000" in anchor,
     f"the fork anchored at the distilled checkpoint (step {fork_step:,}) at weight 1")
m2 = re.search(r"The anchor: sidecar .*?final_model_exception\.magnet\.pt, set at step ([\d,]+)", crashres)
m3 = re.search(r"now (0\.\d+) \(age ([\d,]+)\)", crashres)
hold(bool(m2) and int(m2.group(1).replace(",", "")) == fork_step and bool(m3) and 0.0 < float(m3.group(1)) < 1.0,
     f"the restart read the anchor from the crash save's own sidecar, set at the same step, and resumed mid-anneal "
     f"(weight {m3.group(1) if m3 else '?'} at age {m3.group(2) if m3 else '?'})")
coef = series(B, M.TAG_COEF)
# an update's scalars are dumped at the NEXT rollout's step (the loop dumps before the update), and the launch's last
# dump carries the last update's: so each recorded weight is w at the step of some EARLIER-or-equal dump
dump_steps = sorted({s for s, _v in series(B, "train/approx_kl")} | {s for s, _v in series(B, "rust_env/games_ended")})
fills = [fork_step] + dump_steps


def w_at(step):
    age = step - fork_step
    return 0.0 if age >= ANNEAL else 1.0 - age / float(ANNEAL)


hold(len(coef) >= 3 and all(any(abs(v - w_at(t)) < 1e-6 for t in fills if t <= s) for s, v in coef),
     f"train/magnet_coef is max(0, 1 - age / {ANNEAL}) at a rollout's end, for every update: {[(s, round(v, 4)) for s, v in coef]}")
vals = [v for _s, v in coef]
hold(vals == sorted(vals, reverse=True) and sum(0.0 < v < 1.0 for v in vals) >= 2 and vals[-1] == 0.0,
     "the weight only falls, takes values strictly between 0 and 1, and ends at exactly 0: the anneal was crossed IN "
     "a process (the term folded at weight 0)")
hold("the leak stop" in anchor or "injected leak stop" in anchor, "the crash save was written between two weights of the anneal")
hold("past its anneal" in plain and "MAGNET slot" not in plain and "MAGNET slot" in anchor and "MAGNET slot" in crashres,
     "the extension STARTED past the anneal: no magnet slot, plain PPO; the two earlier processes had the slot")
last_coef = max(s for s, _v in coef) if coef else 0
kl_b = series(B, M.TAG_KL)
hold(kl_b and max(s for s, _v in kl_b) == last_coef and max(s for s, _v in series(B, "train/approx_kl")) > last_coef,
     f"train/magnet_kl stops at step {last_coef:,}; the extension's updates after it log PPO alone")
hold(not series(B, OT.TAG_POLICY_KL), "no teacher scalar exists in stage B")
hold((B / "final_model.magnet.pt").exists(), "the expired anchor is still saved beside stage B's final (a fork of it never re-anchors)")
hold("play: exit 0" in status, "one engine plays stage B's final against the teacher: legal games end to end")
hold("SMOKE COMPLETE" in status, "the driver ran every step")
print("SMOKE-CHECK:", "OK" if not bad else f"{len(bad)} PROBLEM(S)")
sys.exit(0 if not bad else 3)
