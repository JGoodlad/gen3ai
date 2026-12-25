// Feed a recorded battle through the extension's session and a running box: `node replay.mjs URL TOKEN` (stdin: the
// battle). Prints every decision's frame text, with a page reload at every 5th and a lost reader at every 7th.
import fs from 'node:fs';
import { Box } from '../extension/box.js';
import { BattleSession, keyword } from '../extension/session.js';

const [url, token] = process.argv.slice(2);
const rec = JSON.parse(fs.readFileSync(0, 'utf8'));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const box = new Box({ url, token });
const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open: (q, ops) => box.openReader(q, ops) });
const skip = new Set(tables.room_skip);
const log = [];
const frames = [];
for (let i = 0; i < rec.messages.length; i++) {
	const lines = rec.messages[i];
	await s.onMessage(lines);
	for (const ln of lines) if (ln !== '' && !skip.has(keyword(ln)) && !['request', 'error'].includes(keyword(ln))) log.push(ln);
	const d = rec.decisions[frames.length];
	if (d?.after !== i + 1) continue;
	const k = frames.length + 1;
	if (k % 5 === 0) {
		await s.onMessage(['|init|battle', ...log, `|player|${s.side}|`]);
		await s.onMessage([`|player|${s.side}|${rec.name}|1|`]);
		await s.onMessage([lines.find((ln) => ln.startsWith('|request|'))]);
	}
	if (k % 7 === 0) {
		s.lost = true;
		await s.retry();
	}
	frames.push(s.decision?.frame.raw ?? `none: ${s.dead}`);
	s.onSent(`/choose ${d.token}|${s.rqid}`);
}
s.closeReader();
console.log(JSON.stringify({ frames, dead: s.dead }));
