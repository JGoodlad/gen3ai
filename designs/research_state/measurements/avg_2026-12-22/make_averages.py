"""AVG: build the averaged checkpoints, and write / check the cross's manifest. A frozen record of the registration.

    python make_averages.py build      # average, write under OUT, record every sha256 in averages.json
    python make_averages.py identity   # the self-test file: the average of THREE COPIES of one checkpoint (lineage 1)
    python make_averages.py register   # files.json: three finals, three averages, G1's seven references
    python make_averages.py check      # re-hash every file, and rebuild every average in memory (exit 1 on a difference)

CPU only. The sources are READ from the run dirs; nothing is ever written under ``models/``.

THE AVERAGE. The base is the lineage's NEWEST source (the 460M checkpoint): its zip is copied member for member and only
``policy.pth`` is rewritten. Inside ``policy.pth``, tensor by tensor (:func:`average`):

* ``ridealong.*`` (exploration ensembles and random-network-distillation twins: training only, never read by a forward
  that picks a move) is COPIED from the 460M checkpoint, its running normalisation state (``obs_mean``, ``obs_var``,
  ``obs_count``, ``err_*``) included. A running mean and the network it normalises stay one checkpoint's.
* every other tensor that is not floating point must be IDENTICAL in the three sources and is copied. One that differs
  is a refusal, never a rounding.
* every other floating-point tensor is the arithmetic mean, computed in float64 and rounded once to its own dtype.
  LayerNorm weights and biases are ordinary parameters and are averaged. A key outside ``ridealong.`` that names
  running state (:data:`RUNNING`) is a refusal: the network has none.

The write is in place into the base's own state dict, so key order, metadata and the storage the three extractor
names share are the base's. The optimiser state and ``data`` are the 460M checkpoint's bytes: an average is a file to
PLAY, never one to resume training from.
"""
import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
MODELS = Path("/home/goodlad/dev/gen3ai/models")
FINALS = Path("/home/goodlad/gen3ai_archive/x74_swap_dose/finals/r4")
OUT = Path("/home/goodlad/gen3ai_archive/avg_2026-12-22")
RECORD, FILES = HERE / "averages.json", HERE / "files.json"
SEEDS = (7371, 7372, 7373)
#: (step, sha256) of each lineage's 440M, 450M and 460M checkpoint, oldest first
SOURCES = {
    7371: ((440000152, "fe29117df8313a584cf0c043f8acea70a46744d81690a640790ecb2930c647cc"),
           (450000200, "2d785b89b0ce0082cd04ebe9b6c559dc07f23ef72611f1095273b6a4e36f4831"),
           (460000234, "9690a74965be44a01e7ffc869eb0ad745ce01b4281291db611e7102dcab1f56f")),
    7372: ((440000181, "803b9199c53bc167a66c5f5198646fdc6bb81ca4adfddf67316b22739c44c154"),
           (450000136, "608ab9d005743af561a4e036af851f84870cad755d3c9b9e9242425d9a31a0e4"),
           (460000212, "6e2442f9a6d1fea7788f6b48707e4d740a415547c8613d0fcd68695e58167fb7")),
    7373: ((440000099, "1b8e66e1f7601257781ad8d538bebe8a8a950fa94763c7b855b50aee0bb9cd8f"),
           (450000180, "bf7277b766f7e48ed45281ee1bc0475371f565dfd4f8eaa725980da74d9a8e22"),
           (460000012, "5ec91c4b5f0fb9ce0fbed617453f112e9a3b786aff4fdd29eff80d94bb591950")),
}
COPIED = "ridealong."
RUNNING = re.compile(r"(^|\.)(running_|num_batches|obs_(mean|var|count)|err_(mean|var|seen)|ema_)")
POLICY = "policy.pth"


def sha256_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_path(seed, step):
    return MODELS / f"rb_x74_swapdose_s{seed}" / "checkpoints" / f"checkpoint_{step}_steps.zip"


def state(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return torch.load(io.BytesIO(z.read(POLICY)), map_location="cpu", weights_only=True)


def average(sds):
    """``(the averaged state dict, counts)`` of ``sds``, oldest first; the last one is the base and is written into."""
    base = sds[-1]
    if any(list(s) != list(base) for s in sds):
        raise SystemExit("REFUSED: the sources do not hold the same keys in the same order")
    n = {"averaged": 0, "averaged_that_differed": 0, "copied_training_only": 0, "copied_non_float": 0}
    new = {}
    for k, b in base.items():
        ts = [s[k] for s in sds]
        if any(t.dtype != b.dtype or t.shape != b.shape for t in ts):
            raise SystemExit(f"REFUSED: {k} changes dtype or shape between the sources")
        if k.startswith(COPIED):
            n["copied_training_only"] += 1
        elif not b.is_floating_point():
            if any(not torch.equal(t, b) for t in ts):
                raise SystemExit(f"REFUSED: {k} ({b.dtype}) is not floating point and differs between the sources")
            n["copied_non_float"] += 1
        else:
            if RUNNING.search(k):
                raise SystemExit(f"REFUSED: {k} names running state outside {COPIED}: no rule averages it")
            if any(not bool(torch.isfinite(t).all()) for t in ts):
                raise SystemExit(f"REFUSED: {k} holds a non-finite value")
            new[k] = (torch.stack([t.double() for t in ts]).sum(0) / len(ts)).to(b.dtype)
            n["averaged"] += 1
            n["averaged_that_differed"] += int(any(not torch.equal(t, b) for t in ts))
    with torch.no_grad():
        for k, v in new.items():
            base[k].copy_(v)
    bad = [k for k, v in new.items() if not torch.equal(base[k], v)]   # names that share a storage must agree
    if bad:
        raise SystemExit(f"REFUSED: {len(bad)} names share a storage and average differently, e.g. {bad[:3]}")
    return base, n


def write_zip(base_zip, sd, out):
    """``base_zip`` member for member with ``policy.pth`` replaced by ``sd``. The bytes depend on the inputs alone."""
    buf = io.BytesIO()
    torch.save(sd, buf)
    with zipfile.ZipFile(base_zip) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as dst:
        for i in src.infolist():
            dst.writestr(zipfile.ZipInfo(i.filename, date_time=(1980, 1, 1, 0, 0, 0)),
                         buf.getvalue() if i.filename == POLICY else src.read(i.filename))


def make(paths, out):
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists")
    if MODELS.resolve() in out.resolve().parents:
        raise SystemExit(f"REFUSED: {out} is under models/")
    out.parent.mkdir(parents=True, exist_ok=True)
    sd, n = average([state(p) for p in paths])
    tmp = out.with_suffix(".tmp")
    write_zip(paths[-1], sd, tmp)
    tmp.rename(out)
    return n


def beside(seed, d):
    """The play tool wants the run's model_config.json and metadata.json beside a zip: the 460M final's own copies."""
    for f in ("model_config.json", "metadata.json"):
        shutil.copyfile(FINALS / f"rb_x74_swapdose_s{seed}" / f, d / f)


def sources(seed):
    out = []
    for step, sha in SOURCES[seed]:
        p = source_path(seed, step)
        if sha256_of(p) != sha:
            raise SystemExit(f"REFUSED: {p} does not hash to its registered sha256")
        out.append(p)
    return out


def out_path(seed):
    return OUT / "averages" / f"avg3_s{seed}" / "avg3_440M_450M_460M.zip"


def build():
    rec = {"schema": "avg3_averages_v1", "torch": torch.__version__, "averages": []}
    for seed in SEEDS:
        ps, out = sources(seed), out_path(seed)
        n = make(ps, out)
        beside(seed, out.parent)
        rec["averages"].append({
            "id": f"avg_s{seed}", "seed": seed, "path": str(out), "sha256": sha256_of(out), "tensors": n,
            "sources": [{"path": str(p), "step": st, "sha256": sh} for p, (st, sh) in zip(ps, SOURCES[seed])],
            "beside": {f: sha256_of(out.parent / f) for f in ("model_config.json", "metadata.json")}})
        print(f"avg_s{seed} {rec['averages'][-1]['sha256']} {n}")
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")


def identity():
    seed = SEEDS[0]
    p = sources(seed)[-1]
    out = OUT / "selftest" / f"three_copies_s{seed}" / "three_copies_460M.zip"
    n = make([p, p, p], out)
    beside(seed, out.parent)
    a, b = state(p), state(out)
    same = list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    print(f"three copies of {p}\n -> {out}\n    sha256 {sha256_of(out)}; {n}; every tensor bit-equal to the source: {same}")
    return 0 if same else 1


def register():
    g1 = json.loads(G1.read_text())
    finals = {e["seed"]: e for e in g1["calibrated"] if e["id"].startswith("s460_")}
    rows = [{"id": f"fin_s{s}", "family": "fin", "seed": s, "step": finals[s]["step"], "sha256": finals[s]["sha256"],
             "path": finals[s]["path"], "finals_json": finals[s]["finals_json"]} for s in SEEDS]
    for a in json.loads(RECORD.read_text())["averages"]:
        rows.append({"id": a["id"], "family": "avg", "seed": a["seed"], "step": a["sources"][-1]["step"],
                     "sha256": a["sha256"], "path": a["path"], "finals_json": None,
                     "what": "the mean of the lineage's 440M, 450M and 460M checkpoints (averages.json); step is the newest"})
    for r in rows:
        r["legs"] = g1["panels"]
    doc = {"schema": "avg3_files_v1", "play_pin": g1["play_pin"], "panels": g1["panels"], "pairs": g1["pairs"],
           "calibrated": rows, "references": g1["references"]}
    FILES.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{FILES}: {len(rows)} rows, {len(doc['references'])} references")


def check():
    bad = 0
    doc = json.loads(FILES.read_text())
    for e in [*doc["calibrated"], *doc["references"]]:
        ok = sha256_of(e["path"]) == e["sha256"]
        bad += not ok
        print(("OK   " if ok else "DIFF ") + e["id"])
    for a in json.loads(RECORD.read_text())["averages"]:
        sd, _n = average([state(p) for p in sources(a["seed"])])
        got = state(a["path"])
        ok = list(sd) == list(got) and all(torch.equal(sd[k], got[k]) for k in sd)
        bad += not ok
        print(("OK   " if ok else "DIFF ") + f"{a['id']} rebuilt from its sources, tensor for tensor")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="make_averages.py")
    ap.add_argument("cmd", choices=("build", "identity", "register", "check"))
    sys.exit({"build": build, "identity": identity, "register": register, "check": check}[ap.parse_args().cmd]() or 0)
