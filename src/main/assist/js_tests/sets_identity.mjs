// THE NETWORK'S PART IS BYTE FOR BYTE THE SAME WITH THE LADDER SET TABLE ON AND OFF. Recorded decisions (stdin: [{row,
// outputs, mask, answers}], from `testdata/readout.npz`; `answers`: the box's `/v1/sets` answer for each opposing
// Pokemon, made by `ladder_sets.py` itself) are drawn by the core's own code (`extension/present.js`) twice: with no
// table (the network's belief) and with the table's answers, through the same `setsource.js` the core asks the box
// with. Each pair is saved by the add-on's own saver. Printed: what differs, for `extension_test.py` to judge.
//   the network's rows (token, label, p, order, marks), the win estimate, the forecast's names, order and shares, the
//   trapping marks (held), and the saved `advice` events must be equal; the drawn cards must differ where the table answered
import fs from 'node:fs';
import { calcStats } from '../extension/team.js';
import { likelyMoves } from '../extension/calc.js';
import { decodeArrays, Decoder } from '../extension/decode.js';
import { adviceRecord, present } from '../extension/present.js';
import { SetSource } from '../extension/setsource.js';
import { eventsOf, memory, saverOver } from './lookback_game.mjs';

const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const decoder = new Decoder(tables);
const HELLO = { sets: { v: 1, sha256: 'x', days: ['2026-05-18', '2026-11-30'], test_flag: false } };
const TOKENS = { 0: 'switch A', 1: 'switch B', 2: 'switch C', 3: 'switch D', 4: 'switch E', 5: 'switch F', 6: 'move surf', 7: 'move icebeam', 8: 'move toxic', 9: 'move protect', 10: 'move struggle' };
const tick = () => new Promise((r) => setTimeout(r, 0));

/**
 * A stand-in for the damage numbers that leans on what it is given as the real one does: their active Pokemon's moves
 * are the shown and the likely ones (`likelyMoves`, the table's where it answered), each with a KO chance, our switches
 * probably trapped, Toxic curable (so the cure line follows the table), Earthquake returned by Counter.
 */
const position = (mons) => {
	const foe = mons.find((m) => m.active && !m.fainted) || mons[0];
	if (!foe) return null;
	const theirs = [...foe.seen.map((m) => m.id), ...likelyMoves(foe)];
	const mv = (id, o = {}) => ({ id, name: id, kind: 'damage', pct: [30, 40], ko: { one: 0.25, two: 1 }, ...o });
	return {
		us: [{ key: 'p1: A', id: 'swampert', species: 'Swampert', active: true, fainted: false, hp: [300, 404] }],
		them: mons.map((m) => ({ id: m.id, species: m.species, active: m.active, fainted: m.fainted, ability: { id: 'x', name: 'X', src: 'assumed' }, stats: calcStats(tables, m.id, 100, [0, 0, 0, 0, 0, 0], [31, 31, 31, 31, 31, 31], 'hardy') })),
		out: [{ to: foe.id, active: true, moves: [mv('surf', { back: 'mirrorcoat' }), mv('icebeam', { back: 'mirrorcoat' }), { id: 'toxic', name: 'toxic', kind: 'status', effect: { does: 'badly poisons', fails: null }, cures: ['refresh', 'rest'] },
			{ id: 'protect', name: 'protect', kind: 'status', chance: 1 }] }],
		in: [{ to: 'p1: A', active: true, moves: theirs.map((id) => mv(id, { back: 'counter' })) }],
		trap: { ours: { verdict: 'likely', p: 0.9, by: 'Magnet Pull', request: 'maybe' }, theirs: null }, protect: { ours: { n: 0, chance: 1 }, theirs: { n: 0, chance: 1 } },
	};
};

const BE = { kind: 'box', model: { id: 'm', name: 'M', best: true } };
const decisions = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = [];
const saved = { off: { store: memory(), pieces: [] }, on: { store: memory(), pieces: [] } };
for (const k of ['off', 'on']) saved[k].saver = saverOver(saved[k].store, saved[k].pieces);
const facts = () => ({ side: 'p1', name: 'Me', playing: true, ended: false, watch: false, server: 'public', where: 'public', hosts: { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' },
	room: 'battle-gen3ou-9', rated: false, format: 'gen3ou', team: null, backend: 'box', versions: { addon: 'test', format: 1 }, settings: {}, model: { id: 'm', name: 'M', sha256: 'f'.repeat(64) } });
let t = 0;
let pseq = 0;
// the battle's lines as the saver needs them: the start, a request per decision, a turn after it, the end
const INIT = ['|init|battle', '|title|Me vs. Them', '|t:|1798000000', '|player|p1|Me|1|', '|player|p2|Them|2|1500', '|', '|switch|p1a: A|Swampert, M|100/100', '|switch|p2a: Z|Skarmory, F|100/100', '|turn|1'];
const request = (rqid) => [`|request|${JSON.stringify({ rqid, side: { name: 'Me', pokemon: [{ ident: 'p1: A', details: 'Swampert, M', condition: '404/404', active: true }] }, active: [{ moves: [{ id: 'surf', move: 'Surf' }] }] })}`];
const msg = (lines) => {
	pseq++;
	for (const k of ['off', 'on']) saved[k].saver.in('b', facts, { page: 'p', pseq, at: ++t, c: 1, lines });
};
msg(INIT);
for (const [i, dec] of decisions.entries()) {
	const out = decodeArrays(dec.outputs);
	const row = decodeArrays({ row: dec.row }).row;
	const slots = decoder.oppSlots(row);
	const intent = decoder.intent(out);
	const frame = { b64: dec.row.b64, mask: dec.mask, tokens: TOKENS, turn: i + 1, rqid: i + 2, n: 1 };
	msg(request(frame.rqid));
	const net = decoder.pick(out, frame, null);
	const x = { d: { id: `d${i}`, frame }, be: BE, sha256: 'f'.repeat(64), out, slots, intent, options: [], forced: false, ms: 5, net };
	// the table off: no box (the network's belief); on: the box answers with the table, as the core asks it
	const off = await present({ decoder, x, attach: (mons) => new SetSource().attach(mons, { hello: null, place: 'public', call: null, name: (id) => decoder.moveName(id) }), position: async (m) => position(m), people: true });
	const src = new SetSource();
	const call = async (body) => ({ sets: body.mons.map((m) => dec.answers[`${m.species}|${m.shown.join(',')}`] ?? null) });
	const ask = (mons) => src.attach(mons, { hello: HELLO, place: 'public', call, name: (id) => decoder.moveName(id) });
	await present({ decoder, x, attach: ask, position: async (m) => position(m), people: true });          // (asks the box)
	await tick();
	await tick();
	const on = await present({ decoder, x, attach: ask, position: async (m) => position(m), people: true });  // (drawn again with the answers)
	const net0 = (a) => ({ pick: a.answer.pick.map(({ cure: _c, back: _b, endure: _e, ...r }) => r), win: a.answer.win, held: a.answer.held, model: a.answer.model,
		intent: a.answer.intent.map(({ rare: _r, ...r }) => r), team: a.answer.team });
	const same = JSON.stringify(net0(off)) === JSON.stringify(net0(on));
	const recOff = adviceRecord(x, off.answer, ++t);
	const recOn = adviceRecord(x, on.answer, t);
	saved.off.saver.advice('b', facts, recOff);
	saved.on.saver.advice('b', facts, recOn);
	const viewOf = (a) => ({ status: 'ready', mons: a.answer.mons, intent: a.answer.intent, pick: a.answer.pick });
	saved.off.saver.shown('b', facts, { at: t, rqid: frame.rqid, view: viewOf(off) });
	saved.on.saver.shown('b', facts, { at: t, rqid: frame.rqid, view: viewOf(on) });
	results.push({
		decision: i, same, advice_equal: JSON.stringify(recOff) === JSON.stringify(recOn),
		sources: on.answer.mons.map((m) => [m.id, m.setSource.source]), sources_off: off.answer.mons.map((m) => m.setSource.source),
		guesses_differ: on.answer.mons.some((m, j) => JSON.stringify(m.setSource.guesses ?? m.guesses) !== JSON.stringify(off.answer.mons[j].guesses)),
		decoder_field_kept: on.answer.mons.every((m, j) => JSON.stringify(m.guesses) === JSON.stringify(off.answer.mons[j].guesses)),
		rare: on.answer.intent.filter((r) => r.rare).map((r) => [r.id, r.rare.p]),
		lines_differ: JSON.stringify(on.answer.pick) !== JSON.stringify(off.answer.pick) || JSON.stringify(on.answer.calc) !== JSON.stringify(off.answer.calc),
	});
	msg(['|', `|move|p2a: Z|Spikes|p1a: A`, '|', '|upkeep', `|turn|${i + 2}`]);
}
msg(['|', '|win|Me']);
for (const k of ['off', 'on']) {
	await saved[k].saver.games.get('b').chain;
	await saved[k].saver.flush();
}
const evOff = eventsOf(saved.off.pieces);
const evOn = eventsOf(saved.on.pieces);
const pick = (ev, kind) => ev.filter((e) => e.k === kind).map(({ seq: _s, ...e }) => JSON.stringify(e));
console.log(JSON.stringify({ results, saved: {
	advice_off: pick(evOff, 'advice'), advice_on: pick(evOn, 'advice'),
	shown_sources: evOn.filter((e) => e.k === 'shown').map((e) => e.view.mons.map((m) => m.setSource?.source ?? null)),
	shown_sources_off: evOff.filter((e) => e.k === 'shown').map((e) => e.view.mons.map((m) => m.setSource?.source ?? null)),
} }));
