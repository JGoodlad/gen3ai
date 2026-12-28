"""GROW-1 (§3, §4): the launches' argv files and the list of every banked file they and the crosses name, hashed.

    python make_argv.py            # writes argv_stage_{a,b,c}_s550N.txt and files_draft.json here
    python make_argv.py --check    # re-derives them and compares; exit 1 on any difference (re-hashes every file: 1 minute)

Stage A is one launch a student (a), stage B two: the anchored fork to +10M (b), then a second fork to +40M that restores X76's
trailing magnet (c). `@END_A_PLUS_10M@` / `_40M@` are filled by launch_driver.sh from the step stage A's file records, and
`@END_A_FILE@` with that file. No file of models/ or of the archive is written. files_draft.json is not a manifest."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = Path("/home/goodlad/dev/gen3ai/models")
X76 = Path("/home/goodlad/gen3ai_archive/x76_swap_dose/finals")
FILES = HERE / "files_draft.json"
PIN = "2120cd6722657a80a5afdacdd186afe8ab2fd37e"      # the commit the memory cell ran at: the shared compile cache is keyed by it
MICRO = ("1024", "2", "64")          # micro-batch, stage A's and stage B's accumulation: 2,048 did not fit (§6.2, 2026-12-28)
# When the five opponents enter (§3.4). "" = the trainer's own schedule: bots alone until the first evaluation at 2M. THE ONE-LINE
# ALTERNATIVE, from the first game: " --self-play-start-wr -0.2 --self-play-full-wr -0.1"
OPPONENTS_FROM = ""
PICK = (3, 7, 11, 15, 19)            # five of the teacher's twenty pool snapshots, evenly spaced from oldest to newest
RATE = "6.977041180841337e-05"       # the saved rate of all three teachers (COOL's PREREG §4.2)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entry(role, seed, p, step, **kw):
    return {"role": role, "lineage": seed, "step": step, "path": str(p), "sha256": sha(p), **kw}


def main():
    out, files = {}, []
    for n in (1, 2, 3):
        run = MODELS / f"rb_x74_swapdose_s737{n}"
        teacher = run / "final_model.zip"
        t = entry("teacher", n, teacher, json.loads((run / "metadata.json").read_text())["num_timesteps"])
        files.append(t)
        pool = sorted((run / "snapshots").glob("snapshot_*.zip"))
        if len(pool) != 20:
            sys.exit(f"{run}/snapshots holds {len(pool)} snapshots, not 20")
        opp = []
        for i in PICK:
            step = int(pool[i].stem.split("_")[1])
            files.append(entry("opponent", n, pool[i], step))
            opp.append(f"{pool[i]}:t{n}_{round(step / 1e6)}M")
        for r, m in ((3, 520), (4, 540)):
            d = X76 / f"r{r}/rb_x76_swapdose_s738{n}"
            f = json.loads((d / "finals.json").read_text())
            e = entry(f"control_{m}M", n, d / "final_model.zip", f["step"], finals_json=str(d / "finals.json"))
            if f["files"]["final_model.zip"]["sha256"] != e["sha256"]:
                sys.exit(f"{d}: the archive's record names other bytes")
            files.append(e)
        d = X76.parent.parent / f"cool/finals/rb_cool_s738{n}"
        f = json.loads((d / "finals.json").read_text())
        files.append(entry("cool", n, d / "final_model.zip", f["step"], finals_json=str(d / "finals.json")))
        for m in (510, 530):         # these two marks exist only as periodic checkpoints in models/
            (p,) = (MODELS / f"rb_x76_swapdose_s738{n}/checkpoints").glob(f"checkpoint_{m}0?????_steps.zip")
            files.append(entry(f"control_{m}M", n, p, int(p.stem.split("_")[1])))
        out[f"argv_stage_a_s550{n}.txt"] = (
            f"--restart-interval-hours 24 --pin-commit {PIN} --arch production --d-model 256 --trunk-ffn-dim 512 --allow-nonproduction-arch"
            f" --ent-coef 0 --behaviour-check warn --n-epochs 2 --batch-size {MICRO[0]} --grad-accum-steps {MICRO[1]} --lr 0.0003 --max-lr 0.0006"
            f" --online-teacher {teacher} --online-teacher-sha256 {t['sha256']} --online-teacher-obs-gap accept"
            f" --stable-opponents {','.join(opp)} --stable-opponent-selfplay-share 1.0{OPPONENTS_FROM}"
            f" --team-mix w_forum_v1@ABC:0.5 --team-mix-sides both"
            f" --checkpoint-every-steps 1000000 --steps 20000000 --seed 550{n} --device cuda --log-level periodic --run-name rb_grow1a_s550{n}\n")
        shared = (f" --ent-coef 0 --behaviour-check warn --n-epochs 10 --grad-accum-steps {MICRO[2]}", f" --max-lr 0.0006"
                  f" --stable-opponents {','.join(opp)} --stable-opponent-selfplay-share 0.5")
        out[f"argv_stage_b_s550{n}.txt"] = (
            f"--restart-interval-hours 24 --pin-commit {PIN} --model @END_A_FILE@"
            f" --allow-empty-pool{shared[0]} --fork-lr {RATE}{shared[1]}"
            f" --magnet-kl-coef 1.0 --magnet-anneal-steps 10000000"
            f" --checkpoint-every-steps 1000000 --steps @END_A_PLUS_10M@ --seed 550{n} --device cuda --log-level periodic --run-name rb_grow1b_s550{n}\n")
        out[f"argv_stage_c_s550{n}.txt"] = (
            f"--restart-interval-hours 24 --pin-commit {PIN} --model {MODELS}/rb_grow1b_s550{n}/final_model.zip"
            f"{shared[0]}{shared[1]} --magnet-kl-coef 0.05 --magnet-anneal-steps 0"
            f" --checkpoint-every-steps 1000000 --steps @END_A_PLUS_40M@ --seed 550{n} --device cuda --log-level periodic --run-name rb_grow1c_s550{n}\n")
    out["files_draft.json"] = json.dumps({"schema": "grow1_files_draft_v1", "note": "every banked file GROW-1 names; not a manifest (files_a1.json ... files_b.json are)",
                                          "files": files}, indent=1) + "\n"
    bad = []
    for name, text in out.items():
        p = HERE / name
        if "--check" in sys.argv:
            if not p.is_file() or p.read_text() != text:
                bad.append(name)
        else:
            p.write_text(text)
    print(f"{len(out)} files, {len(files)} hashes: " + ("DIFFERENT: " + ", ".join(bad) if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
