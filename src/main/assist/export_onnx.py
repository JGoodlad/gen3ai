"""Export a catalogue model for the browser, and gate the export against PyTorch.

    python -m main.assist.export_onnx --model x74_r4_s7371 --rows DIR [--ort DIR]

It writes ``network.onnx`` (the :class:`main.assist.readout.AssistReadout` of the checkpoint, every operator run in
fp32 as here) and a manifest under ``catalogue.bundle_dir()/<checkpoint sha256>/``. The manifest is written only when
the GATE passes: the exported file runs on onnxruntime-web's WebAssembly build, the one the extension ships, over every
row in ``DIR`` (real decisions, at least :data:`MIN_ROWS`; ``rows.f32`` / ``masks.f32``), and

* our best action is the same at every row whose two best differ by more than :data:`TIE_EPS` in log-probability (the
  rows inside it are counted, never judged);
* every probability is within :data:`MAX_P` of PyTorch's, and every believed stat within :data:`MAX_STAT` points;
* every integer output (which candidates, which species, which moves) is equal at every row outside a selection tie.

The exporter needs ``onnx``, ``onnxruntime``, ``onnxscript`` and ``onnx-ir``, which no environment file declares: they are
read from a directory of their own (``$GEN3AI_ASSIST_PYLIB``; README.md says how to fill it), never installed into
the shared environment.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from main.assist.catalogue import BUNDLE_SCHEMA, bundle_dir, load_catalogue, sha256_file
from main.assist.readout import OUTPUTS, build_readout, run_row
from utils.paths import src_path

CACHE = Path.home() / ".cache" / "gen3ai" / "chrome_addon"
OPSET = 18
#: Two best actions closer than this (log-probability) have no "best" that two correct programs must agree on.
TIE_EPS = 1e-3
MAX_P = 1e-3
MAX_STAT = 0.05
#: Fewer real decisions than this are a smoke, never a gate.
MIN_ROWS = 2000


def add_pylib() -> None:
    d = Path(os.environ.get("GEN3AI_ASSIST_PYLIB", CACHE / "pylib"))
    sys.path.append(str(d))
    try:
        import onnxruntime  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"{exc}: the export tools are not in {d}; see src/main/assist/README.md (For developers)") from exc


def translations() -> Dict[Any, Any]:
    """The operators this network uses that torch 2.8's exporter cannot translate, each written out in ONNX."""
    import torch
    from onnxscript import opset18 as op

    def index_put(self: Any, indices: Any, values: Any, accumulate: bool = False) -> Any:
        assert not accumulate
        if any(i is None for i in indices):          # x[:, :, idx] = v
            (d,) = [j for j, i in enumerate(indices) if i is not None]
            idx = indices[d]
            assert len(idx.shape) == 1
            perm = [d] + [j for j in range(len(self.shape)) if j != d]
            full = [int(x) for x in self.shape]
            full[d] = int(idx.shape[0])
            v = op.Transpose(op.Expand(op.CastLike(values, self), op.Constant(value_ints=full)), perm=perm)
            r = op.ScatterND(op.Transpose(self, perm=perm), op.Unsqueeze(op.Cast(idx, to=7), op.Constant(value_ints=[-1])), v)
            return op.Transpose(r, perm=[perm.index(j) for j in range(len(perm))])
        idx = [op.Unsqueeze(op.Cast(i, to=7), op.Constant(value_ints=[-1])) for i in indices]
        is_bool = self.dtype.name == "BOOL"          # ScatterND has no bool kernel everywhere: go through int32
        data = op.Cast(self, to=6) if is_bool else self
        v = op.Cast(values, to=6) if is_bool else op.CastLike(values, self)
        shape = op.Concat(op.Shape(idx[0], start=0, end=1), op.Shape(data, start=len(indices)), axis=0)
        r = op.ScatterND(data, op.Concat(*idx, axis=-1), op.Expand(v, shape))
        return op.Cast(r, to=9) if is_bool else r

    def sort_stable(self: Any, stable: Any = None, dim: int = -1, descending: bool = False) -> Any:
        # ONNX TopK gives equal values in index order: with k = the whole axis it is a stable sort
        k = op.Gather(op.Shape(self), op.Constant(value_ints=[dim]), axis=0)
        return op.TopK(self, k, axis=dim, largest=1 if descending else 0, sorted=1)

    def _double(x: Any) -> Any:
        return op.Cast(x, to=11)

    def expm1(self: Any) -> Any:                     # through fp64, where exp(x) - 1 keeps an fp32 result's digits
        return op.CastLike(op.Sub(op.Exp(_double(self)), _double(op.Constant(value_float=1.0))), self)

    def sigmoid(self: Any) -> Any:                   # onnxruntime's fp32 Sigmoid is a clamped approximation
        one = _double(op.Constant(value_float=1.0))
        return op.CastLike(op.Div(one, op.Add(one, op.Exp(op.Neg(_double(self))))), self)

    def log_sigmoid(self: Any) -> Any:               # the default, log(sigmoid(x)), is wrong below about -18
        d = _double(self)
        zero, one = _double(op.Constant(value_float=0.0)), _double(op.Constant(value_float=1.0))
        return op.CastLike(op.Sub(op.Min(zero, d), op.Log(op.Add(one, op.Exp(op.Neg(op.Abs(d)))))), self)

    def same(input: Any, stride: Any = None) -> Any: # a memory-layout note, no arithmetic
        return op.Identity(input)

    ops = torch.ops
    table = {ops.aten.index_put.default: index_put, ops.aten.sort.stable: sort_stable, ops.aten.expm1.default: expm1,
            ops.aten.sigmoid.default: sigmoid, ops.aten.log_sigmoid.default: log_sigmoid,
            ops.prims.inductor_force_stride_order.default: same}
    for target, fn in table.items():                 # the exporter SKIPS a translation whose parameter names differ, silently
        known = {a.name for a in target._schema.arguments}
        assert set(inspect.signature(fn).parameters) <= known, f"{target}: {fn} names a parameter outside {known}"
    return table


def export(mod: Any, row: np.ndarray, mask: np.ndarray, out: Path) -> None:
    """The readout as one self-contained .onnx: traced on one row, then folded by onnxruntime's basic passes."""
    import onnx
    import onnxruntime as ort
    import torch
    for p in mod.parameters():
        p.requires_grad_(False)
    torch.backends.mha.set_fastpath_enabled(False)   # the fused attention op has no ONNX form; the plain one is the same math
    try:
        prog = torch.onnx.export(mod, (torch.as_tensor(row[None].copy()), torch.as_tensor(mask[None].copy())), None,
                                 input_names=["observation", "action_mask"], output_names=[n for n, _ in OUTPUTS],
                                 opset_version=OPSET, dynamo=True, optimize=False, verbose=False,
                                 custom_translation_table=translations())
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    assert prog is not None
    with tempfile.TemporaryDirectory() as td:
        raw, lean = Path(td) / "raw.onnx", Path(td) / "lean.onnx"
        prog.save(str(raw))
        m = onnx.load(str(raw))
        for n in m.graph.node:                       # 85 % of the raw file is the exporter's stack traces
            del n.metadata_props[:]
            n.doc_string = n.name = ""
        for x in [*m.graph.initializer, *m.graph.input, *m.graph.output]:
            del x.metadata_props[:]
        del m.graph.value_info[:]
        del m.graph.metadata_props[:]
        del m.metadata_props[:]
        onnx.save(m, str(lean))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC      # standard ONNX operators only
        so.optimized_model_filepath = str(out)
        so.log_severity_level = 3
        ort.InferenceSession(str(lean), so, providers=["CPUExecutionProvider"])


def compare(mod: Any, rows: np.ndarray, masks: np.ndarray, blob: np.ndarray) -> Dict[str, Any]:
    """PyTorch against the exported run, row by row: the gate's numbers (no verdict)."""
    shapes = [(n, k, v.shape) for (n, k), v in zip(OUTPUTS, run_row(mod, rows[0], masks[0]).values())]
    width = sum(int(np.prod(s)) for _, _, s in shapes)
    if blob.size != width * len(rows):
        raise SystemExit(f"the exported run wrote {blob.size} values for {len(rows)} rows of {width}")
    blob = blob.reshape(len(rows), width)
    worst = {n: 0.0 for n, _, _ in shapes}
    flips: List[int] = []
    near = 0
    int_rows: List[int] = []
    tie_rows = 0
    from agents.model.hypothesis_set import SELECTION_TIE_EPS
    fe = mod.policy.features_extractor
    for i, (row, mask) in enumerate(zip(rows, masks)):
        a = run_row(mod, row, mask)
        hs = fe.last_hypothesis
        tie = min(float(hs.species_tie_gap[0]), float(hs.moves.tie_gap[0])) < 10 * SELECTION_TIE_EPS
        tie_rows += tie
        at = 0
        same = True
        for n, k, s in shapes:
            w = int(np.prod(s))
            b = blob[i, at:at + w]
            at += w
            x = a[n].reshape(-1)
            if k == "i":
                same &= bool(np.array_equal(b.view(np.int32), x))
            elif n == "logp":
                legal = mask > 0
                p, q = np.exp(x[legal].astype(np.float64)), np.exp(b[legal].astype(np.float64))
                worst[n] = max(worst[n], float(np.abs(p - q).max()))
                top = np.sort(x[legal])[::-1]
                if len(top) > 1 and top[0] - top[1] <= TIE_EPS:
                    near += 1
                elif int(np.argmax(np.where(legal, x, -np.inf))) != int(np.argmax(np.where(legal, b, -np.inf))):
                    flips.append(i)
            else:
                worst[n] = max(worst[n], float(np.abs(x.astype(np.float64) - b.astype(np.float64)).max()) if not tie else 0.0)
        if not same and not tie:
            int_rows.append(i)
    return {"rows": len(rows), "changed_best_action": flips, "near_tie_rows": near, "selection_tie_rows": tie_rows,
            "changed_integer_rows": int_rows, "max_abs_difference": worst}


def verdict(g: Dict[str, Any]) -> bool:
    w = dict(g["max_abs_difference"])
    stat = w.pop("spread")
    return g["rows"] >= MIN_ROWS and not g["changed_best_action"] and not g["changed_integer_rows"] and max(w.values()) <= MAX_P and stat <= MAX_STAT


def load_rows(d: Path) -> Tuple[np.ndarray, np.ndarray]:
    masks = np.fromfile(d / "masks.f32", "<f4").reshape(-1, 11)
    return np.fromfile(d / "rows.f32", "<f4").reshape(len(masks), -1), masks


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.assist.export_onnx")
    ap.add_argument("--model", required=True, help="a catalogue id")
    ap.add_argument("--rows", type=Path, required=True, help="a directory with rows.f32 and masks.f32")
    ap.add_argument("--ort", type=Path, default=CACHE / "vendor" / "ort", help="onnxruntime-web's files, as shipped")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    add_pylib()
    from main.live.policy import ModelPolicy
    model = {m.id: m for m in load_catalogue()[1]}[a.model]
    mod = build_readout(ModelPolicy(str(model.path)).model.policy)
    rows, masks = load_rows(a.rows)
    dest = bundle_dir() / model.sha256
    work = dest.with_name(model.sha256 + ".new")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    net = work / "network.onnx"
    print(f"[export] {model.name}: exporting (a few minutes)", flush=True)
    export(mod, rows[0], masks[0], net)
    print(f"[export] {net.stat().st_size / 1e6:.1f} MB; running {len(rows)} rows in WebAssembly", flush=True)
    out = work / "run.bin"
    r = subprocess.run(["node", str(src_path("main", "assist", "e2e", "onnx_run.mjs")), f"--ort={a.ort}", f"--model={net}",
                        f"--rows={a.rows / 'rows.f32'}", f"--masks={a.rows / 'masks.f32'}", f"--out={out}"],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise SystemExit(f"the exported network did not run: {r.stderr[-2000:]}")
    speed = json.loads(r.stdout.strip().splitlines()[-1])
    g = compare(mod, rows, masks, np.fromfile(out, "<f4"))
    out.unlink()
    g["speed"] = speed
    g["passed"] = verdict(g)
    print(json.dumps(g, indent=1), flush=True)
    if not g["passed"]:
        print(f"[export] GATE FAILED: nothing published ({work} kept for the diagnosis)", file=sys.stderr)
        return 1
    g["changed_best_action"], g["changed_integer_rows"] = 0, 0
    (work / "manifest.json").write_text(json.dumps({
        "schema": BUNDLE_SCHEMA, "checkpoint_sha256": model.sha256, "outputs": [n for n, _ in OUTPUTS], "gate": g,
        "files": [{"name": "network.onnx", "sha256": sha256_file(net), "size": net.stat().st_size}]}, indent=1) + "\n")
    shutil.rmtree(dest, ignore_errors=True)
    work.replace(dest)
    print(f"[export] published {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
