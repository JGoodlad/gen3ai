// Proof 1: feed the room messages `record.py` captured from `main.live.client` through the add-on's own session and the
// box's reader, and compare every decision's frame with the one the live client computed: the same text, byte for byte.
//   node parity.mjs --url=… --token=FILE --dir=DIR [--reload=1] [--drop=1]
// --reload also rejoins the room at every 5th decision, as a page reload does (the server's log so far, then the open
// request again); --drop loses the reader at every 7th decision, so it is rebuilt from the recorded operations.
import fs from 'node:fs';
import path from 'node:path';
import { Box } from '../extension/box.js';
import { BattleSession, keyword } from '../extension/session.js';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const box = new Box({ url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() });
const skip = new Set(tables.room_skip);
let frames = 0;
let bad = 0;
let reloads = 0;
for (const f of fs.readdirSync(o.dir).filter((x) => x.endsWith('.json')).sort()) {
	const rec = JSON.parse(fs.readFileSync(path.join(o.dir, f)));
	const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open: (q, ops) => box.openReader(q, ops) });
	const log = [];
	let k = 0;
	for (let i = 0; i < rec.messages.length; i++) {
		const lines = rec.messages[i];
		await s.onMessage(lines);
		for (const ln of lines) if (ln !== '' && !skip.has(keyword(ln)) && !['request', 'error'].includes(keyword(ln))) log.push(ln);
		const d = rec.decisions[k];
		if (!d || d.after !== i + 1) continue;
		k++;
		if (o.drop && k % 7 === 0) {
			s.lost = true;
			await s.retry();
		}
		if (o.reload && k % 5 === 0) {
			reloads++;
			// as the server sends it to a page that is not logged in yet, every other time: HP in percent
			const seen = reloads % 2 ? log : log.map((ln) => ln.replace(/(\d+)\/(\d+)/g, (_, a, b) => `${Math.ceil((100 * a) / b)}/100`));
			await s.onMessage(['|init|battle', '|title|x', ...seen, `|player|${s.side}|`], reloads % 2 ? rec.name : 'Guest 1');
			await s.onMessage([`|player|${s.side}|${rec.name}|1|`]);
			log.push(`|player|${s.side}|`, `|player|${s.side}|${rec.name}|1|`);
			await s.onMessage([lines.find((ln) => ln.startsWith('|request|'))]);
		}
		frames++;
		if (s.decision?.frame.raw !== d.raw) {
			bad++;
			if (bad < 5) console.log(`${f} decision ${k}: ${s.dead || (s.decision ? 'frames differ' : 'no decision')}`);
		}
		if (d.token) s.onSent(`/choose ${d.token}|${s.rqid}`);
	}
	if (s.dead) console.log(f, 'DEAD', s.dead);
	s.closeReader();
}
console.log(JSON.stringify({ dir: o.dir, frames, differing: bad, reloads }));
process.exit(bad || !frames ? 1 : 0);
