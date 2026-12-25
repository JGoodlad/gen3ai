// The in-browser reader against the box's: feed recorded battles to the WASM reader and compare every decision's frame
// (row, mask, tokens, turn, rqid) with the one `main.live.client` recorded, as text.
//   node wasm_parity.mjs --wasm=FILE --data=REPO/data/pokemon --dirs=DIR,DIR
import fs from 'node:fs';
import path from 'node:path';
import { loadReader } from '../extension/reader.js';
import { BattleSession } from '../extension/session.js';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const data = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(o.data, n)))]));
const open = await loadReader(fs.readFileSync(o.wasm), data);
let frames = 0;
let bad = 0;
let battles = 0;
const ms = [];
for (const dir of o.dirs.split(',')) {
	for (const f of fs.readdirSync(dir).filter((x) => x.endsWith('.json')).sort()) {
		const rec = JSON.parse(fs.readFileSync(path.join(dir, f)));
		const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open });
		battles++;
		let k = 0;
		for (let i = 0; i < rec.messages.length; i++) {
			const t = performance.now();
			await s.onMessage(rec.messages[i]);
			ms.push(performance.now() - t);
			const d = rec.decisions[k];
			if (!d || d.after !== i + 1) continue;
			k++;
			frames++;
			if (s.decision?.frame.raw !== d.raw) {
				bad++;
				if (bad < 6) console.log(f, k, s.dead || 'frames differ');
			}
			if (d.token) s.onSent(`/choose ${d.token}|${s.rqid}`);
		}
	}
}
ms.sort((a, b) => a - b);
console.log(JSON.stringify({ battles, frames, differing: bad, ms_median: ms[ms.length >> 1], ms_max: ms.at(-1) }));
process.exit(bad || !frames ? 1 : 0);
