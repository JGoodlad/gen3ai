// The panel's damage numbers against what happened: `node hits.mjs READER.wasm DATA_DIR OPPONENT_TEAM_FILE [--default]`
// (stdin: a recorded battle, as `e2e/record.py` writes it).
//
// The battle is read line by line by the add-on's own reader. Just before every damaging move, the calculation is asked
// for that move at that moment, with the opponent's TRUE set entered (as the player could by hand); the hit that follows
// in the record must be one of the sixteen rolls it gave (the crit's sixteen when the record says it was a crit).
// For our own Pokemon the HP is exact. For the opponent's only a percent is shown, so a roll must exist that takes some
// HP the bar allowed before to the percent shown after. Hits the record cannot pin on one roll are counted and skipped.
import fs from 'node:fs';
import path from 'node:path';
import { loadReader } from '../extension/reader.js';
import { BattleSession, keyword } from '../extension/session.js';
import { moveKey, parsePacked, toID } from '../extension/team.js';

const [wasm, data, oppFile, flag] = process.argv.slice(2);
const rec = JSON.parse(fs.readFileSync(0, 'utf8'));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(data, n)))]));
const open = await loadReader(fs.readFileSync(wasm), files);
const side = /"side":\{[^}]*"id":"(p[12])"/.exec(rec.messages.flat().find((ln) => ln.startsWith('|request|')))?.[1];
const foe = side === 'p1' ? 'p2' : 'p1';

// the operations exactly as the add-on's session makes them (the framing, and our choices where they were made)
const none = { feed: async () => ({ frame: null }), choose: async () => {}, label: async () => ({ label: null }), close: async () => {}, replayed: { frame: null, at: null, label: null } };
const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open: async () => none });
for (const m of rec.messages) await s.onMessage(m);

// the opponent's true sets, as a player who knew them would enter them
const question = { sets: {}, moves: {} };
for (const m of parsePacked(fs.readFileSync(oppFile, 'utf8').trim())) {
	const id = toID(m.species);
	question.sets[id] = { spreads: [{ nature: m.nature[0].toUpperCase() + m.nature.slice(1), evs: m.evs, w: 1 }], ivs: m.ivs, items: [m.item], abilities: [toID(m.ability)],
		src: { spread: 'edited', item: 'edited', ability: 'edited' } };
	question.moves[id] = m.moves.map(moveKey);
}
if (flag === '--default') {
	// instead: what the add-on assumes with no network beside it (Smogon's most used spread first), to see the range's cover
	const sets = JSON.parse(fs.readFileSync(path.join(data, '..', '..', 'src', 'main', 'assist', 'testdata', 'sets.json'), 'utf8'));
	for (const id of Object.keys(question.sets)) {
		const k = sets.species[id];
		question.sets[id] = { spreads: k.spreads.map(([nature, evs, w]) => ({ nature, evs, w })), items: k.items.slice(0, 4).map(([i]) => i), abilities: k.abilities.map(([a]) => a) };
	}
}

const reader = await open({ side, name: s.name, team: s.team }, []);
const shown = (hp, max) => {          // the percent Showdown shows for hp of max
	const p = Math.ceil((100 * hp) / max);
	return p === 100 && hp < max ? 99 : p;
};
const out = { hits: 0, inside: 0, crits: 0, ours: 0, theirs: 0, skipped: {}, outside: [], moves: {} };
const skip = (why) => {
	out.skipped[why] = (out.skipped[why] || 0) + 1;
};
const EFFECT = new Set(['-supereffective', '-resisted', '-crit']);
for (const op of s.ops) {
	if (op.c !== undefined) {
		await reader.choose(op.c);
		continue;
	}
	for (let i = 0; i < op.w.length; i++) {
		const ln = op.w[i];
		const p = ln.split('|');
		let before = null;
		if (keyword(ln) === 'move' && p[4] && p[2].slice(0, 2) !== p[4].slice(0, 2) && !ln.includes('[miss]') && !ln.includes('[still]')) {
			// what follows: the lines about this hit, then its one damage line
			let j = i + 1;
			let crit = false;
			while (j < op.w.length && EFFECT.has(keyword(op.w[j]))) crit ||= keyword(op.w[j++]) === '-crit';
			const d = op.w[j]?.split('|');
			const direct = d && d[1] === '-damage' && d[2] === p[4] && !op.w[j].includes('[from]');
			const again = direct && op.w[j + 1] && (keyword(op.w[j + 1]) === '-damage' || EFFECT.has(keyword(op.w[j + 1]))) && op.w[j + 1].split('|')[2] === p[4];
			if (direct && !again) before = { crit, after: d[3], mover: p[2].slice(0, 2), move: toID(p[3]), from: ln.includes('[from]') };
			else if (direct) skip('a move that hits more than once');
		}
		if (before) {
			const r = await reader.calc(question);
			if (r.error) throw new Error(r.error);
			const mine = before.mover === side;
			const table = mine ? r.out.find((x) => x.active) : r.in.find((x) => x.active);
			const m = table?.moves.find((x) => x.id === before.move || (x.id.startsWith('hiddenpower') && before.move === 'hiddenpower'));
			const [hpAfter] = before.after.split(' ')[0].split('/').map(Number);
			if (!m) skip(`a move the table does not hold (${before.move})`);
			else if (m.kind !== 'damage') skip(`${m.kind}: ${m.why || before.move}`);
			else {
				const rolls = before.crit ? m.crit_rolls : m.rolls;
				let ok;
				if (!mine) {                                  // our Pokemon was hit: exact HP
					const had = r.us.find((x) => x.active).hp[0];
					ok = hpAfter === 0 ? rolls.some((x) => x >= had) : rolls.includes(had - hpAfter);
					out.ours++;
				} else {                                      // theirs: a percent before and after
					const t = r.them.find((x) => x.active);
					const max = t.hp[1];
					const could = Array.from({ length: max }, (_, k) => k + 1).filter((hp) => shown(hp, max) === t.hp_pct);
					ok = could.some((hp) => rolls.some((x) => (hpAfter === 0 ? x >= hp : x < hp && shown(hp - x, max) === hpAfter)));
					out.theirs++;
				}
				out.hits++;
				out.crits += before.crit;
				out.moves[m.id] = (out.moves[m.id] || 0) + 1;
				if (ok) out.inside++;
				else out.outside.push({ turn: r.turn, line: ln, crit: before.crit, after: before.after, rolls, pct: m.pct, range: m.range?.pct });
			}
		}
		await reader.feedCalc([ln], question);
	}
}
console.log(JSON.stringify(out));
