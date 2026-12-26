// THE LADDER SET TABLE in the add-on: which guesses about an opposing Pokemon's unshown moves are shown (`numbers.js`
// `believed`, the one owner), asked of the box without ever delaying advice (`setsource.js`), on every line about a move
// not yet shown (`advice.js`, `calc.js` `likelyMoves`), the "rare on this set" mark beside the network's forecast, and
// the label under each Pokemon in "Their sets" (`panel.js`). The table's own figures are held by `ladder_sets_test.py`.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import '../extension/numbers.js';
import { annotate, RARE_ON_SET } from '../extension/advice.js';
import { likelyMoves } from '../extension/calc.js';
import { GUESS_FLOOR, GUESS_MAX } from '../extension/decode.js';
import { applies, ASK_AGAIN_MS, fromAnswer, SetSource, shownOf } from '../extension/setsource.js';

const N = globalThis.Gen3Numbers;
const HELLO = { sets: { v: 1, sha256: 'ab', days: ['2026-05-18', '2026-11-30'], test_flag: false } };
const g = (...x) => x.map(([id, p]) => ({ id, name: id, p }));
/** A decoder's card: the network's own belief in `guesses`, and the table's answer beside it in `setSource`. */
const card = (o = {}) => ({ slot: 0, id: 'salamence', species: 'Salamence', active: true, fainted: false, seen: [{ id: 'brickbreak', name: 'Brick Break' }], open: 3,
	guesses: g(['dragondance', 0.8], ['earthquake', 0.6]), hpType: null, hpTypes: [], ...o });
const LADDER = { species: 'salamence', source: 'ladder', why: null, n: 5042, moves: [['hiddenpower', 0.62], ['fireblast', 0.43947], ['dragonclaw', 0.4], ['flamethrower', 0.123752], ['rockslide', 0.11], ['earthquake', 0.105], ['dragondance', 0.1], ['roar', 0.05], ['counter', 0.03]] };
const tick = () => new Promise((r) => setTimeout(r, 0));

// ---------------------------------------------------------------- the one owner of what is shown, and its labels
test('what "Their sets" shows is decided in one place: the table where it answered, else the network\'s belief', () => {
	const c = card();
	assert.deepEqual(N.believed(c), { source: null, guesses: c.guesses, why: null, n: null, days: null, test: false }, 'a card saved before the table: as before, no label');
	const net = card({ setSource: { source: 'network' } });
	assert.equal(N.believed(net).source, 'network');
	assert.equal(N.believed(net).guesses, net.guesses, 'the network\'s own guesses, untouched');
	const lad = card({ setSource: fromAnswer(LADDER, card(), (id) => id, HELLO.sets.days) });
	assert.equal(N.believed(lad).source, 'ladder');
	assert.deepEqual(N.believed(lad).guesses.map((x) => [x.id, x.p]), [['hiddenpower', 0.62], ['fireblast', 0.43947], ['dragonclaw', 0.4], ['flamethrower', 0.123752], ['rockslide', 0.11], ['earthquake', 0.105]]);
	assert.deepEqual(lad.guesses, card().guesses, 'the decoder\'s field keeps the network\'s belief');
});

test('the label under each Pokemon in each of the four situations, and the test flag', () => {
	const said = (s) => N.setSource(N.believed(card({ setSource: s })));
	assert.equal(said(fromAnswer(LADDER, card(), (id) => id)), 'counted from ladder games');
	for (const why of ['none_shown', 'no_table', 'few_sets']) assert.equal(said({ source: 'usage', why, n: 3, guesses: [] }), 'from usage statistics');
	assert.equal(said({ source: 'network' }), 'the model\'s guess');
	assert.equal(N.setSource(N.believed(card())), null, 'a game saved before this: no label');
	assert.equal(said({ ...fromAnswer({ ...LADDER, test_flag: true }, card(), (id) => id) }), 'counted from ladder games (test flag)');
	// the tooltips say why
	const full = (s) => N.setSourceFull(N.believed(card({ setSource: s })));
	assert.match(full(fromAnswer(LADDER, card(), (id) => id, HELLO.sets.days)), /rated games on Showdown \(2026-05-18 to 2026-11-30\): 5,042 sets hold the moves it has shown/);
	assert.match(full({ source: 'usage', why: 'none_shown', guesses: [] }), /^Nothing shown yet: Smogon's usage statistics/);
	assert.match(full({ source: 'usage', why: 'few_sets', n: 3, guesses: [] }), /^Fewer than 5 sets .* \(3 sets\)/);
	assert.match(full({ source: 'usage', why: 'no_table', guesses: [] }), /^Too few ladder games of this species/);
	assert.match(full({ source: 'network' }), /^The network's own belief/);
	assert.match(full({ ...fromAnswer({ ...LADDER, test_flag: true }, card(), (id) => id) }), /TEST FLAG: .*--set-table-for-test-servers/);
});

test('the table\'s guesses follow the network\'s rule: not shown, a tenth or more, at most six, none with four shown; Hidden Power named by the network\'s type', () => {
	assert.equal(GUESS_FLOOR, 0.1);
	assert.equal(GUESS_MAX, 6);
	const s = fromAnswer({ ...LADDER, moves: [['brickbreak', 0.9], ...LADDER.moves] }, card({ hpType: 'Fire' }), (id) => `N:${id}`);
	assert.deepEqual(s.guesses.map((x) => x.name), ['Hidden Power Fire', 'N:fireblast', 'N:dragonclaw', 'N:flamethrower', 'N:rockslide', 'N:earthquake']);
	assert.equal(fromAnswer(LADDER, card({ open: 0 }), (id) => id).guesses.length, 0);
	assert.equal(fromAnswer(LADDER, card(), (id) => (id === 'hiddenpower' ? 'Hidden Power' : id)).guesses[0].name, 'Hidden Power', 'no type a half or more: no type named');
	assert.deepEqual(shownOf(card({ seen: [{ id: 'hiddenpowerflying' }, { id: 'earthquake' }] })), ['earthquake', 'hiddenpower']);
});

// ---------------------------------------------------------------- the lines about a move not yet shown take its figure
const position = (moves, them = {}) => ({ out: [{ to: 'salamence', active: true, moves }], in: [{ to: 'p1: Skarmory', active: true, moves: [] }],
	them: [{ id: 'salamence', species: 'Salamence', active: true, fainted: false, ability: { id: 'intimidate', name: 'Intimidate', src: 'assumed' }, ...them }],
	trap: { ours: null, theirs: null }, protect: { ours: { n: 0, chance: 1 }, theirs: { n: 0, chance: 0.5 } } });
const mv = (id, o = {}) => ({ id, name: id, kind: 'damage', pct: [20, 25], ko: { one: 0, two: 0 }, ...o });
const st = (id, o = {}) => ({ id, name: id, kind: 'status', effect: { does: 'badly poisons', fails: null }, ...o });
const rows = (ids) => ids.map((id, i) => ({ kind: 'move', token: `move ${id}`, label: id, id, p: [0.6, 0.3, 0.1][i] }));
const intent = () => [{ kind: 'move', id: 'earthquake', label: 'Earthquake', seen: false, p: 0.5 }, { kind: 'move', id: 'brickbreak', label: 'Brick Break', seen: true, p: 0.3 },
	{ kind: 'move', id: 'roar', label: 'Roar', seen: false, p: 0.1 }, { kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.1 }];
const tableSays = (guesses) => ({ source: 'ladder', why: null, n: 100, guesses: g(...guesses) });

test('Counter and Mirror Coat (from 10 %), Refresh and Rest (from 20 %) and Endure (from 50 %) take the table\'s figure; the thresholds are unchanged', () => {
	const back = (c) => annotate({ pick: rows(['earthquake']), intent: intent(), calc: position([mv('earthquake', { back: 'counter' })]), mons: [c] }).pick[0].back;
	// the network finds Counter likely, the table does not: no line; and the other way round, with the table's figure
	assert.equal(back(card({ guesses: g(['counter', 0.4]), setSource: tableSays([['counter', 0.09]]) })), undefined);
	assert.deepEqual(back(card({ guesses: g(['counter', 0.02]), setSource: tableSays([['counter', 0.12]]) })), { by: 'counter', sure: false, p: 0.12 });
	assert.deepEqual(back(card({ guesses: g(['counter', 0.4]), setSource: { source: 'network' } })), { by: 'counter', sure: false, p: 0.4 }, 'where the table does not apply: the network\'s');
	const cure = (c) => annotate({ pick: rows(['toxic']), intent: intent(), calc: position([st('toxic', { cures: ['refresh', 'rest'] })]), mons: [c] }).pick[0].cure;
	assert.equal(cure(card({ guesses: g(['rest', 0.6]), setSource: tableSays([['rest', 0.19]]) })), undefined);
	assert.deepEqual(cure(card({ guesses: g(['rest', 0.05]), setSource: tableSays([['rest', 0.2]]) })), { by: 'rest', sure: false, p: 0.2 });
	const endure = (c) => annotate({ pick: rows(['earthquake']), intent: intent(), calc: position([mv('earthquake', { ko: { one: 0.5, two: 1 } })]), mons: [c] }).pick[0].endure;
	assert.equal(endure(card({ guesses: g(['endure', 0.9]), setSource: tableSays([['endure', 0.49]]) })), undefined);
	assert.deepEqual(endure(card({ guesses: g(['endure', 0.1]), setSource: tableSays([['endure', 0.5]]) })), { shown: false, p: 0.5, chance: 0.5 });
});

test('which unshown moves get numbers (and a column in "their moves into your switch-ins") follows the table', () => {
	assert.deepEqual(likelyMoves(card({ setSource: tableSays([['fireblast', 0.44], ['roar', 0.05]]) })), ['fireblast']);
	assert.deepEqual(likelyMoves(card({ setSource: { source: 'network' } })), ['dragondance', 'earthquake']);
});

// ---------------------------------------------------------------- "rare on this set": a mark, nothing moved or changed
test('a forecast move the table gives under 5 % on this set is marked, keeps its row, place and the network\'s figure', () => {
	assert.equal(RARE_ON_SET, 0.05);
	const figure = (c, id) => ({ earthquake: 0.105, roar: 0.03 })[id] ?? 0;
	for (const calc of [position([mv('earthquake')]), null]) {
		const plain = annotate({ pick: rows(['earthquake']), intent: intent(), calc, mons: [card()] });
		const a = annotate({ pick: rows(['earthquake']), intent: intent(), calc, mons: [card()], setFigure: figure });
		assert.deepEqual(a.intent.map((r) => [r.id, r.p, r.label, r.seen]), plain.intent.map((r) => [r.id, r.p, r.label, r.seen]), 'names, order, percentages untouched');
		assert.deepEqual(a.intent.map((r) => r.rare ?? null), [null, null, { p: 0.03 }, null], 'only the unshown move under 5 %; never a shown one, never "Any other move"');
		assert.deepEqual(a.pick, plain.pick);
	}
	// a figure of exactly 5 % is not "under"; no figure (the table did not answer for it) is no mark
	assert.equal(annotate({ pick: rows(['earthquake']), intent: intent(), calc: null, mons: [card()], setFigure: () => 0.05 }).intent[2].rare, undefined);
	assert.equal(annotate({ pick: rows(['earthquake']), intent: intent(), calc: null, mons: [card()], setFigure: () => null }).intent[2].rare, undefined);
	assert.equal(N.rare({ p: 0.03 }), 'rare on this set (3%)');
	assert.equal(N.rare({ p: 0.001 }), 'rare on this set (<1%)');
});

// ---------------------------------------------------------------- asking the box: never in the way of advice
const asker = (answer = () => ({ sets: [LADDER] })) => {
	const calls = [];
	return { calls, call: async (body) => (calls.push(body), typeof answer === 'function' ? answer(body) : answer) };
};

test('the table is asked only for a game on Showdown, of a box that says it has it (the bench\'s flag: any game)', async () => {
	assert.equal(applies(HELLO, 'public'), true);
	for (const place of ['demo', 'local', 'other']) assert.equal(applies(HELLO, place), false);
	assert.equal(applies({ sets: { ...HELLO.sets, test_flag: true } }, 'local'), true);
	assert.equal(applies({ best: 'x' }, 'public'), false, 'an older box says nothing of a table');
	assert.equal(applies(null, 'public'), false, 'no box');
	for (const [hello, place] of [[null, 'public'], [{ best: 'x' }, 'public'], [HELLO, 'demo'], [HELLO, 'local']]) {
		const a = asker();
		const s = new SetSource();
		const c = card();
		const figure = s.attach([c], { hello, place, call: a.call, name: (id) => id });
		assert.deepEqual(c.setSource, { source: 'network' });
		assert.equal(figure(c, 'roar'), null);
		await tick();
		await tick();
		assert.equal(a.calls.length, 0, `${place}: ${JSON.stringify(hello)}`);
	}
	// and the same box is asked for a game on Showdown (so the silence above is the rule's, not a dead asker's)
	const a = asker();
	new SetSource().attach([card()], { hello: HELLO, place: 'public', call: a.call, name: (id) => id });
	await tick();
	assert.equal(a.calls.length, 1);
});

test('a slow answer never holds the panel: it draws with the network\'s belief, and once more when the answer is in', async () => {
	let release;
	const a = asker(() => new Promise((r) => { release = () => r({ sets: [LADDER] }); }));
	const s = new SetSource();
	let redraws = 0;
	const c1 = card();
	const f1 = s.attach([c1], { hello: HELLO, place: 'public', call: a.call, name: (id) => id, then: () => redraws++ });
	assert.deepEqual(c1.setSource, { source: 'network' }, 'at once, without waiting');
	assert.equal(f1(c1, 'roar'), null);
	await tick();
	assert.deepEqual(a.calls, [{ where: 'public', mons: [{ species: 'salamence', shown: ['brickbreak'] }] }]);
	// asked again while the question is out: not asked twice
	s.attach([card()], { hello: HELLO, place: 'public', call: a.call, name: (id) => id });
	await tick();
	assert.equal(a.calls.length, 1);
	release();
	await tick();
	assert.equal(redraws, 1);
	const c2 = card();
	const f2 = s.attach([c2], { hello: HELLO, place: 'public', call: a.call, name: (id) => id, then: () => redraws++ });
	assert.equal(c2.setSource.source, 'ladder');
	assert.equal(f2(c2, 'roar'), 0.05);
	assert.equal(f2(c2, 'hiddenpowerice'), 0.62, 'a typed Hidden Power is the table\'s one Hidden Power');
	assert.equal(f2(c2, 'sleeptalk'), 0, 'a move the answer does not list: none counted');
	await tick();
	assert.equal(a.calls.length, 1, 'the answer is kept by species and shown set: never asked per frame');
	// a new shown move is a new question
	s.attach([card({ seen: [{ id: 'brickbreak' }, { id: 'fireblast' }] })], { hello: HELLO, place: 'public', call: a.call, name: (id) => id });
	await tick();
	assert.deepEqual(a.calls[1].mons, [{ species: 'salamence', shown: ['brickbreak', 'fireblast'] }]);
	// a usage answer is drawn as one, with no rare mark
	const u = new SetSource();
	const b = asker({ sets: [{ species: 'salamence', source: 'usage', why: 'few_sets', n: 3, moves: [['roar', 0.01]] }] });
	u.attach([card()], { hello: HELLO, place: 'public', call: b.call, name: (id) => id });
	await tick();
	await tick();
	const c3 = card();
	assert.equal(u.attach([c3], { hello: HELLO, place: 'public', call: b.call, name: (id) => id })(c3, 'roar'), null);
	assert.equal(c3.setSource.source, 'usage');
});

test('an old box (404 route), a box that does not answer, and a null answer are quiet: the network\'s belief stays', async () => {
	let now = 1000;
	const fail = (code) => async () => { throw Object.assign(new Error('x'), { code }); };
	const s = new SetSource({ now: () => now });
	let redraws = 0;
	const calls = [];
	const call = (code) => async (body) => (calls.push(body), fail(code)());
	s.attach([card()], { hello: HELLO, place: 'public', call: call('route'), name: (id) => id, then: () => redraws++ });
	await tick();
	await tick();
	const c = card({ id: 'skarmory' });
	s.attach([c], { hello: HELLO, place: 'public', call: call('route'), name: (id) => id });
	assert.deepEqual(c.setSource, { source: 'network' });
	await tick();
	assert.equal(calls.length, 1, 'a box that does not know the route is not asked again soon');
	assert.equal(redraws, 0);
	now += 10 * ASK_AGAIN_MS + 1;
	s.attach([card()], { hello: HELLO, place: 'public', call: call('network'), name: (id) => id });
	await tick();
	await tick();
	assert.equal(calls.length, 2);
	s.attach([card()], { hello: HELLO, place: 'public', call: call('network'), name: (id) => id });
	await tick();
	assert.equal(calls.length, 2, 'a question that failed waits before it is asked again');
	// the service answers null for a game the table does not apply to: kept as the network's
	const n = new SetSource();
	const a = asker({ sets: [null] });
	n.attach([card()], { hello: { sets: { ...HELLO.sets, test_flag: true } }, place: 'local', call: a.call, name: (id) => id, then: () => redraws++ });
	await tick();
	await tick();
	const c2 = card();
	n.attach([c2], { hello: HELLO, place: 'public', call: a.call, name: (id) => id });
	assert.deepEqual(c2.setSource, { source: 'network' });
	assert.equal(redraws, 0);
});

test('an answer under the bench\'s flag says test flag, on the card the saved view carries', async () => {
	const s = new SetSource();
	const hello = { sets: { ...HELLO.sets, test_flag: true } };
	const a = asker({ sets: [{ ...LADDER, test_flag: true }] });
	s.attach([card()], { hello, place: 'local', call: a.call, name: (id) => id });
	await tick();
	await tick();
	const c = card();
	s.attach([c], { hello, place: 'local', call: a.call, name: (id) => id });
	assert.equal(c.setSource.test, true);
	assert.equal(c.setSource.source, 'ladder');
	assert.deepEqual(c.setSource.days, HELLO.sets.days);
	assert.equal(a.calls[0].where, 'local');
});

// ---------------------------------------------------------------- the panel: the label, the guesses, the mark
class El {
	constructor(tag) { Object.assign(this, { tag, kids: [], attrs: {}, dataset: {}, style: {}, className: '', classList: { toggle() {} } }); }
	append(...kids) { this.kids.push(...kids); }
	replaceChildren(...kids) { this.kids = kids; }
	querySelector(sel) { return this.all(sel.slice(1))[0] ?? null; }
	setAttribute(k, v) { this.attrs[k] = v; }
	addEventListener(type, f) { (this.on ??= {})[type] = f; }
	get text() { return this.kids.map((k) => (typeof k === 'string' ? k : k.text)).join(''); }
	all(cls) { return this.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(k.className.split(' ').includes(cls) ? [k] : []), ...k.all(cls)])); }
}
const page = { document: { createElement: (t) => new El(t) }, console };
page.globalThis = page;
for (const f of ['numbers.js', 'rules.js', 'health.js', 'lookback.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);
const viewOf = (mon, intentRows = intent()) => ({ room: 'battle-gen3ou-1', status: 'ready', id: 'x#1', turn: 3, simple: false, forced: false, hidden: false, win: 0.5, chosen: null, guess: null, options: [], tally: { turns: 0 }, last: null,
	intent: intentRows, pick: rows(['earthquake']).map((r, i) => ({ ...r, idx: 6 + i, nick: null })), team: { hidden: 5, rows: [] }, held: { ours: null, theirs: null },
	mons: [{ ...mon, item: { seen: false, guesses: [] }, nature: [], stats: { atk: 1, def: 1, spa: 1, spd: 1, spe: 300 }, range: null }], calc: null });
const drawn = (v) => {
	const p = new page.Gen3Panel({});
	p.dense = 'normal';
	p.pinned = [];
	const body = new El('div');
	body.append(...p.body(v).flat(4).filter(Boolean));
	const now = new El('div');
	now.append(...p.pinned.flat(4).filter(Boolean));
	return now.text + body.text;
};

test('"Their sets" draws the table\'s guesses with its label; a card from before the table draws as before', () => {
	const t = drawn(viewOf(card({ setSource: fromAnswer(LADDER, card(), (id) => id, HELLO.sets.days) })));
	assert.match(t, /Brick Break, hiddenpower 62%, fireblast 44%, dragonclaw 40%, flamethrower 12%, rockslide 11%, earthquake 11%counted from ladder games/);
	assert.doesNotMatch(t, /dragondance 80%/, 'the network\'s belief is not drawn beside it');
	assert.match(drawn(viewOf(card({ setSource: { source: 'network' } }))), /dragondance 80%, earthquake 60%the model's guess/);
	const before = drawn(viewOf(card()));
	assert.match(before, /dragondance 80%, earthquake 60%/);
	assert.doesNotMatch(before, /the model's guess|counted from ladder games|from usage statistics/);
});

test('the forecast row of a move rare on this set carries the small mark, in its place', () => {
	const rowsWith = intent().map((r) => (r.id === 'roar' ? { ...r, rare: { p: 0.03 } } : r));
	const t = drawn(viewOf(card(), rowsWith));
	assert.match(t, /Roar.*rare on this set \(3%\)/s);
	assert.ok(t.indexOf('Earthquake') < t.indexOf('Roar'), 'in the network\'s order');
	assert.doesNotMatch(drawn(viewOf(card())), /rare on this set/);
});
