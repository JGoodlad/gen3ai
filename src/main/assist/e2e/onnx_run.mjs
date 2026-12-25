// Run an exported network over recorded rows on onnxruntime-web's WebAssembly build (what the extension ships) and
// write every output, for `export_onnx --gate` to compare with PyTorch.
//   node onnx_run.mjs --ort=DIR --model=FILE --rows=F32 --masks=F32 --out=FILE [--n=N]
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { OUTPUT_NAMES } from '../extension/network.js';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const ort = await import(pathToFileURL(path.join(o.ort, 'ort.wasm.min.mjs')));
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = pathToFileURL(`${o.ort}/`).href;
let t = performance.now();
const s = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(o.model)), { executionProviders: ['wasm'], graphOptimizationLevel: 'disabled' });
console.log('load ms', Math.round(performance.now() - t));
const f32 = (p) => new Float32Array(fs.readFileSync(p).buffer);
const rows = f32(o.rows);
const masks = f32(o.masks);
const total = masks.length / 11;
const D = rows.length / total;
const N = Math.min(total, Number(o.n || total));
const fd = fs.openSync(o.out, 'w');
const ms = [];
for (let i = 0; i < N; i++) {
	t = performance.now();
	const r = await s.run({ observation: new ort.Tensor('float32', rows.slice(i * D, (i + 1) * D), [1, D]), action_mask: new ort.Tensor('float32', masks.slice(i * 11, (i + 1) * 11), [1, 11]) });
	ms.push(performance.now() - t);
	for (const n of OUTPUT_NAMES) fs.writeSync(fd, new Uint8Array(r[n].data.buffer, r[n].data.byteOffset, r[n].data.byteLength));
}
fs.closeSync(fd);
ms.sort((a, b) => a - b);
console.log(JSON.stringify({ rows: N, ms_median: Math.round(ms[N >> 1]), ms_p99: Math.round(ms[Math.floor(N * 0.99)]) }));
