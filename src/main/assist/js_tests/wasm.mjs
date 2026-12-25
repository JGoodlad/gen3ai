// The in-browser reader on a recorded battle: `node wasm.mjs READER.wasm DATA_DIR` (stdin: the battle). Prints every
// decision's frame, with a lost reader at every 7th, and what it says to a line it does not know.
import fs from 'node:fs';
import path from 'node:path';
import { loadReader } from '../extension/reader.js';
import { BattleSession } from '../extension/session.js';

const [wasm, data] = process.argv.slice(2);
const rec = JSON.parse(fs.readFileSync(0, 'utf8'));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(data, n)))]));
const open = await loadReader(fs.readFileSync(wasm), files);
const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open });
const frames = [];
for (let i = 0; i < rec.messages.length && !s.ended; i++) {
	await s.onMessage(rec.messages[i]);
	const d = rec.decisions[frames.length];
	if (d?.after !== i + 1) continue;
	if ((frames.length + 1) % 7 === 0) {
		s.lost = true;
		await s.retry();
	}
	frames.push(s.decision?.frame.raw ?? `none: ${s.dead}`);
	s.onSent(`/choose ${d.token}|${s.rqid}`);
}
const r = await open({ side: 'p1', name: 'A', team: rec.team }, []);
const refusals = [];
for (const lines of [['|zzznotakeyword|x'], ['|']]) refusals.push(await r.feed(lines).then(() => null, (e) => [e.constructor.name, e.message]));
console.log(JSON.stringify({ frames, dead: s.dead, refusals }));
