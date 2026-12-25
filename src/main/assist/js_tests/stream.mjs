// The in-browser reader over one side's recorded stream: `node stream.mjs READER.wasm DATA_DIR SIDE NAME TEAM < stream`.
// The stream is one protocol line a line, with our own choices as `>choice TOKEN` (the form of
// `src/rust_sim/tests/vectors/called_move_tags/`): one write per `|request|`, the request last. Prints every decision's
// frame, or the refusal. `extension_test.py` holds the output equal to the box's reader on the same stream.
import fs from 'node:fs';
import path from 'node:path';
import { loadReader } from '../extension/reader.js';

const [wasm, data, side, name, team] = process.argv.slice(2);
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(data, n)))]));
const open = await loadReader(fs.readFileSync(wasm), files);
const frames = [];
let refused = null;
try {
	const r = await open({ side, name, team }, []);
	let write = [];
	for (const ln of fs.readFileSync(0, 'utf8').split('\n')) {
		if (ln.startsWith('>choice ')) await r.choose(ln.slice('>choice '.length));
		else if (ln !== '' || write.length) {
			if (ln === '' ) continue;
			write.push(ln);
			if (ln.startsWith('|request|')) {
				const { frame } = await r.feed(write);
				if (frame) frames.push(frame);
				write = [];
			}
		}
	}
	if (write.length) await r.feed(write);
} catch (e) {
	refused = e.message;
}
console.log(JSON.stringify({ frames, refused }));
