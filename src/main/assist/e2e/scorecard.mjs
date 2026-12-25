// The damage numbers against what happened, over recorded battles whose true sets are known.
//   node scorecard.mjs --wasm=READER.wasm --data=DATA_DIR --sets=SETS.json --pool=POOL.json --recs=DIR[,DIR] --out=FILE
//                      [--url=http://127.0.0.1:PORT --token=FILE] [--limit=N]
// A recorded battle (`record.py`) holds one side's messages and that side's team. The other team is looked up in POOL
// (a JSON list of packed teams): the one pool team that holds every Pokemon the opponent showed. Each battle is read line
// by line by the add-on's own reader; just before each damaging move the calculation is asked three ways:
//   truth    the opponent's true set entered            -> the hit must be one of the sixteen rolls (a check of the calc)
//   default  the set the add-on assumes by itself       -> is the hit inside, above or below the default's range?
//   sets     the range over the likely sets             -> is it inside that?
// With --url the default is the add-on's own (the network's belief through the box at each decision); without it, the
// rule with no belief (Smogon's usage alone). Our own Pokemon's HP is exact; the opponent's is a whole-percent bar, so a
// hit within one percent of a range's edge is counted "edge" and not as inside, above or below.
// The battles are our scripted opponents' games on our own teams: they say how the numbers fit THOSE teams, not the ladder's.
import fs from 'node:fs';
import path from 'node:path';
import { Box } from '../extension/box.js';
import { assume, likelyMoves } from '../extension/calc.js';
import { Decoder } from '../extension/decode.js';
import { loadReader } from '../extension/reader.js';
import { BattleSession, keyword } from '../extension/session.js';
import { moveKey, parsePacked, toID } from '../extension/team.js';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(o.data, n)))]));
const open = await loadReader(fs.readFileSync(o.wasm), files);
const sets = JSON.parse(fs.readFileSync(o.sets, 'utf8'));
const pool = JSON.parse(fs.readFileSync(o.pool, 'utf8')).map((t) => ({ packed: t, mons: parsePacked(t) }));
const decoder = new Decoder(tables);
const box = o.url ? new Box({ url: o.url, token: fs.readFileSync(o.token, 'utf8').trim() }) : null;
const model = box ? (await box.hello()).best : null;
const recs = o.recs.split(',').flatMap((d) => fs.readdirSync(d).filter((f) => f.endsWith('.json')).sort().map((f) => path.join(d, f))).slice(0, Number(o.limit || 1e9));

const shown = (hp, max) => {
	const p = Math.ceil((100 * hp) / max);
	return p === 100 && hp < max ? 99 : p;
};
const EFFECT = new Set(['-supereffective', '-resisted', '-crit']);
const none = { feed: async () => ({ frame: null }), choose: async () => {}, label: async () => ({ label: null }), close: async () => {}, replayed: { frame: null, at: null, label: null } };
/** The cards the decoder would make with no network: every stat unknown, so the rule falls back on Smogon's usage. */
const blind = (r) => r.them.map((m) => ({ id: m.id, stats: { atk: 1, def: 1, spa: 1, spd: 1, spe: 1 }, nature: null, item: { seen: m.item.src === 'known', guesses: [] }, guesses: [], seen: [], open: 0, hpType: null, flat: true }));

const tally = () => ({ n: 0, inside: 0, above: 0, below: 0, edge: 0, censored: 0 });
const out = { battles: 0, skipped: {}, truth: { hits: 0, inside: 0, outside: [] }, default: { ours: tally(), theirs: tally() }, sets: { ours: tally(), theirs: tally() }, hits: [] };
const skip = (why) => {
	out.skipped[why] = (out.skipped[why] || 0) + 1;
};

/** Where an observed hit sits against a [lo, hi] range. `did` in the range's unit; `slack`: the reading's error; `ko`: it fainted (it took at least `did`). */
function place(did, [lo, hi], slack, ko) {
	if (did - slack > hi) return 'above';
	if (ko) return 'censored';
	if (did + slack < lo) return 'below';
	return did - slack >= lo && did + slack <= hi ? 'inside' : 'edge';
}

for (const file of recs) {
	const rec = JSON.parse(fs.readFileSync(file, 'utf8'));
	const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open: async (q, ops) => open(q, ops) });
	const side = /"side":\{[^}]*"id":"(p[12])"/.exec(rec.messages.flat().find((ln) => ln.startsWith('|request|')) || '')?.[1];
	if (!side) {
		skip('no request in the record');
		continue;
	}
	const foe = side === 'p1' ? 'p2' : 'p1';
	// the other team: the one pool team holding everything they showed
	const seen = new Set(rec.messages.flat().filter((ln) => /^\|(switch|drag)\|/.test(ln) && ln.split('|')[2].startsWith(foe)).map((ln) => toID(ln.split('|')[3].split(',')[0])));
	const fits = pool.filter((t) => [...seen].every((sp) => t.mons.some((m) => toID(m.species) === sp)));
	const truth = fits.length === 1 ? { sets: {}, moves: {} } : null;
	if (truth) {
		for (const m of fits[0].mons) {
			const id = toID(m.species);
			truth.sets[id] = { spreads: [{ nature: m.nature[0].toUpperCase() + m.nature.slice(1), evs: m.evs, w: 1 }], ivs: m.ivs, items: [m.item], abilities: [toID(m.ability)] };
			truth.moves[id] = m.moves.map(moveKey);
		}
	} else skip(`the other team is ${fits.length ? 'ambiguous' : 'not in the pool'}`);
	let calc = null;            // the calculation's own reader, fed line by line
	let question = null;        // the add-on's own sets, from the latest decision
	let applied = 0;
	let k = 0;
	out.battles++;
	for (let i = 0; i < rec.messages.length && !s.ended && !s.dead; i++) {
		await s.onMessage(rec.messages[i]);
		if (s.team && !calc) calc = await open({ side: s.side, name: s.name, team: s.team }, []);
		for (; calc && applied < s.ops.length; applied++) {
			const op = s.ops[applied];
			if (op.c !== undefined) {
				await calc.choose(op.c);
				continue;
			}
			for (let j = 0; j < op.w.length; j++) {
				const ln = op.w[j];
				const p = ln.split('|');
				let hit = null;
				if (keyword(ln) === 'move' && p[4] && p[2].slice(0, 2) !== p[4].slice(0, 2) && !ln.includes('[miss]') && !ln.includes('[still]')) {
					let x = j + 1;
					let crit = false;
					while (x < op.w.length && EFFECT.has(keyword(op.w[x]))) crit ||= keyword(op.w[x++]) === '-crit';
					const d = op.w[x]?.split('|');
					const direct = d && d[1] === '-damage' && d[2] === p[4] && !op.w[x].includes('[from]');
					const again = direct && op.w[x + 1] && (keyword(op.w[x + 1]) === '-damage' || EFFECT.has(keyword(op.w[x + 1]))) && op.w[x + 1].split('|')[2] === p[4];
					if (direct && !again) hit = { crit, after: d[3], mine: p[2].slice(0, 2) === side, move: toID(p[3]) };
				}
				if (hit && question) {
					const find = (r) => (hit.mine ? r.out.find((e) => e.active) : r.in.find((e) => e.active))?.moves.find((m) => m.id === hit.move || (m.id.startsWith('hiddenpower') && hit.move === 'hiddenpower'));
					const [hpAfter] = hit.after.split(' ')[0].split('/').map(Number);
					const r = await calc.calc(question);
					const m = r.error ? null : find(r);
					if (m && m.kind === 'damage') {
						const ko = hpAfter === 0;
						let did;
						let slack = 0;
						let max;
						if (!hit.mine) {                 // our Pokemon was hit: exact HP
							const me = r.us.find((e) => e.active);
							max = me.hp[1];
							did = (100 * (me.hp[0] - hpAfter)) / max;
						} else {
							did = r.them.find((e) => e.active).hp_pct - hpAfter;
							slack = 1;
						}
						const dir = hit.mine ? 'ours' : 'theirs';
						const base = hit.crit ? m.crit_pct : m.pct;
						const row = { file: path.basename(file), turn: r.turn, dir, move: m.id, crit: hit.crit, ko, did: Math.round(did * 10) / 10, default: base, sets: m.range?.pct ?? null };
						if (base) {
							row.vsDefault = place(did, base, slack, ko);
							out.default[dir].n++;
							out.default[dir][row.vsDefault]++;
						}
						if (m.range && !hit.crit) {
							row.vsSets = place(did, m.range.pct, slack, ko);
							out.sets[dir].n++;
							out.sets[dir][row.vsSets]++;
						}
						if (truth) {
							const t = await calc.calc(truth);
							const tm = t.error ? null : find(t);
							if (tm?.kind === 'damage') {
								const rolls = hit.crit ? tm.crit_rolls : tm.rolls;
								let ok;
								if (!hit.mine) {
									const had = t.us.find((e) => e.active).hp[0];
									ok = ko ? rolls.some((v) => v >= had) : rolls.includes(had - hpAfter);
								} else {
									const th = t.them.find((e) => e.active);
									const could = Array.from({ length: th.hp[1] }, (_, n) => n + 1).filter((hp) => shown(hp, th.hp[1]) === th.hp_pct);
									ok = could.some((hp) => rolls.some((v) => (ko ? v >= hp : v < hp && shown(hp - v, th.hp[1]) === hpAfter)));
								}
								out.truth.hits++;
								out.truth.inside += ok;
								row.truth = ok;
								if (!ok) out.truth.outside.push({ ...row, line: ln, rolls });
							} else skip(`truth: ${tm ? tm.kind : 'the move is not in the table'}`);
						}
						out.hits.push(row);
					} else skip(m ? `default: ${m.kind}` : 'default: the move is not in the table');
				}
				await calc.feedCalc([ln], question);
			}
		}
		const d = rec.decisions[k];
		if (d?.after !== i + 1) continue;
		k++;
		// this decision's read: the sets the add-on would assume from here until the next one
		if (s.decision && calc) {
			const r0 = await calc.calc({ sets: Object.fromEntries(Object.keys(sets.species).map((id) => [id, { spreads: [{ nature: 'Hardy', evs: [0, 0, 0, 0, 0, 0], w: 1 }] }])), moves: {} });
			let cards;
			if (box) {
				const { out: arrays } = await box.infer(model, s.decision.frame);
				cards = decoder.mons(arrays, decoder.oppSlots(s.decision.frame.row));
			} else cards = r0.error ? [] : blind(r0);
			question = { sets: {}, moves: {} };
			for (const c of cards) {
				question.sets[c.id] = assume(tables, sets, c).question;
				// every move of the true set is asked for, so that each hit has a line to be compared with
				question.moves[c.id] = [...new Set([...likelyMoves(c), ...(truth?.moves[c.id] || [])])];
			}
		}
		s.onSent(`/choose ${d.token}|${s.rqid}`);
	}
	if (s.dead) skip(`dead: ${s.dead.slice(0, 60)}`);
	await calc?.close();
	s.closeReader();
}
const rate = (t) => ({ ...t, inside_of_placed: t.inside + t.above + t.below ? Math.round((1000 * t.inside) / (t.inside + t.above + t.below)) / 10 : null });
const summary = { battles: out.battles, network: !!box, skipped: out.skipped, truth: { hits: out.truth.hits, inside: out.truth.inside, outside: out.truth.outside.length },
	default: { ours: rate(out.default.ours), theirs: rate(out.default.theirs) }, sets: { ours: rate(out.sets.ours), theirs: rate(out.sets.theirs) } };
console.log(JSON.stringify(summary, null, 1));
for (const x of out.truth.outside.slice(0, 5)) console.log(JSON.stringify(x));
if (o.out) fs.writeFileSync(o.out, JSON.stringify({ summary, truth_outside: out.truth.outside, hits: out.hits }));
