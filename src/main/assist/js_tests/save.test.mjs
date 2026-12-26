// The saver on a store in memory: what it replaces, what it never does to a battle, and when a piece may leave the browser.
// (`save.mjs` plays a whole battle through it and the reader; `saved_games_test.py` is the box's half.)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { gameId, liveCount, Redactor, roomKey, Saver } from '../extension/save.js';

const rules = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url))).save;
const TOKEN = 'k'.repeat(40);
const INIT = ['|init|battle', '|title|Me vs. Them', '|j|☆Them', '|t:|100', '|player|p1|Me|1|', '|player|p2|Them|2|1500', '|',
	'|switch|p1a: A|Swampert, M|100/100', '|switch|p2a: Nick|Skarmory, F|100/100', '|turn|1'];
const request = (rqid) => [`|request|${JSON.stringify({ rqid, active: [{}], side: { name: 'Me' } })}`];
const TURN = (n) => ['|', '|move|p2a: Nick|Spikes|p1a: A', '|-sidestart|p1: Me|Spikes', '|upkeep', `|turn|${n}`];

function memory() {
	const m = new Map();
	return { m, get: async (k) => structuredClone(m.get(k)), put: async (k, v) => void m.set(k, structuredClone(v)), del: async (k) => void m.delete(k), keys: async () => [...m.keys()] };
}
const facts = (more = {}) => () => ({ side: 'p1', name: 'Me', playing: true, ended: false, watch: false, server: 'public', where: 'public', room: 'battle-gen3ou-77', rated: false,
	format: 'gen3ou', team: null, backend: 'box', versions: {}, settings: {}, ...more });
function make({ store = memory(), send = async (p) => ({ game: p.game, piece: p.piece, sha256: p.sha256 }), cap } = {}) {
	const saver = new Saver({ rules, store, send, now: () => 5000, ...(cap ? { cap } : {}) });
	saver.configure({ on: true, token: TOKEN });
	return { saver, store };
}
const done = async (saver, key = 'b') => {
	await saver.games.get(key)?.chain;
	await saver.flush();
};
const eventsOf = (pieces) => pieces.flatMap((p) => p.body.split('\n').filter(Boolean).map((x) => JSON.parse(x)));

test('the other player is replaced by field, never by a search through the line', () => {
	const r = new Redactor(rules, 'p1', 'Thunder Fan');
	r.learn(['|player|p2|Thunder|7|1400', '|switch|p2a: Thunderbolt|Zapdos|100/100', '|switch|p2a: Fan|Raikou|100/100']);
	const one = (ln) => r.line(ln);
	assert.equal(one('|move|p2a: Thunderbolt|Thunderbolt|p1a: Thunder'), '|move|p2a: Zapdos|Thunderbolt|p1a: Thunder');
	assert.equal(one('|move|p1a: Thunder|Thunder|p2a: Fan|[miss]'), '|move|p1a: Thunder|Thunder|p2a: Raikou|[miss]');
	assert.equal(one('|player|p2|Thunder|7|1400'), '|player|p2|Opponent|1|1400');
	assert.equal(one('|player|p2|Thunder|#custom-avatar|'), '|player|p2|Opponent|1|');
	assert.equal(one('|player|p1|Thunder Fan|3|1500'), '|player|p1|Thunder Fan|3|1500');
	assert.equal(one('|player|p2|'), '|player|p2|');
	assert.equal(one('|win|Thunder'), '|win|Opponent');
	assert.equal(one('|win|Thunder Fan'), '|win|Thunder Fan');
	assert.equal(one('|title|Thunder Fan vs. Thunder'), '|title|Thunder Fan vs. Opponent');
	assert.equal(one('|-message|Thunder forfeited.'), '|-message|Opponent forfeited.');
	assert.equal(one('|-message|Thunder Fan forfeited.'), '|-message|Thunder Fan forfeited.');
	assert.deepEqual(one('|-message|Thunder says Thunder Fan is lucky'), { kind: 'text' });
	assert.equal(one('|-sidestart|p2: Thunder|Spikes'), '|-sidestart|p2: Opponent|Spikes');
	assert.equal(one('|-sidestart|p1: Thunder Fan|Spikes'), '|-sidestart|p1: Thunder Fan|Spikes');
	assert.equal(one('|-curestatus|p2: Fan|slp|[msg]'), '|-curestatus|p2: Raikou|slp|[msg]');
	assert.equal(one('|-ability|p1a: Thunder|Intimidate|[from] ability: Trace|[of] p2a: Fan'), '|-ability|p1a: Thunder|Intimidate|[from] ability: Trace|[of] p2a: Raikou');
	assert.equal(one('|-heal|p2a: Fan|50/100|[from] move: Wish|[wisher] Thunderbolt'), '|-heal|p2a: Raikou|50/100|[from] move: Wish|[wisher] Zapdos');
	assert.equal(one('|-heal|p1a: Thunder|50/100|[from] move: Wish|[wisher] Fan'), '|-heal|p1a: Thunder|50/100|[from] move: Wish|[wisher] Fan', 'our own wisher is ours');
	assert.equal(one('|rated|Tournament battle of Thunder'), '|rated|');
	assert.equal(one('|rated'), '|rated');
	assert.equal(one('|'), '|', 'the simulator\'s divider is a battle line');
	assert.equal(one('|error|[Invalid choice] Can\'t switch: The active Pokémon is trapped'), '|error|[Invalid choice] Can\'t switch: The active Pokémon is trapped');
	assert.deepEqual(one('|error|Thunder muted you'), { kind: 'text' });
	assert.deepEqual(one('|faint|p2a: Never Seen'), { kind: 'name' }, 'a nickname with no species to stand for it is never written');
	assert.deepEqual([one('|c|☆Thunder|hi'), one('Thunder typed this'), one('|j|☆Thunder'), one('|inactive|Thunder has 30 seconds left.'), one('|raw|<b>Thunder</b>'), one('|newthing|x'),
		one('|Thunder Is A Keyword|x'), one('|showteam|p2|Thunderbolt|Zapdos')].map((x) => x.kind), ['chat', 'chat', 'join', 'timer', 'room', 'unknown', 'unknown', 'room']);
	assert.deepEqual(one('|newthing|x'), { kind: 'unknown', keyword: 'newthing' });
	assert.deepEqual(one('|Thunder Is A Keyword|x'), { kind: 'unknown' }, 'a keyword that is not plainly one is not written down either');
	const m = r.message(['|c|☆Thunder|hi', '|', '|faint|p2a: Fan', 'chat']);
	assert.deepEqual(m, { lines: ['|', '|faint|p2a: Raikou'], n: 4, dropped: [{ at: 0, kind: 'chat' }, { at: 3, kind: 'chat' }] });
});

test('a game\'s id is the same wherever it is worked out, and never holds the room', async () => {
	const id = await gameId(TOKEN, 'public', 'battle-gen3ou-1234567890', '100');
	assert.match(id, /^[0-9a-f]{20}$/);
	assert.equal(id, await gameId(TOKEN, 'public', 'battle-gen3ou-1234567890', '100'));
	assert.notEqual(id, await gameId(TOKEN, 'public', 'battle-gen3ou-1234567890', '101'));
	assert.notEqual(id.slice(0, 12), (await gameId('j'.repeat(40), 'public', 'battle-gen3ou-1234567890', '100')).slice(0, 12));
	assert.equal(id.slice(0, 12), await roomKey(TOKEN, 'public', 'battle-gen3ou-1234567890'));
	// the same key as the box's lookup (`saved_games.room_key`, `python -m main.assist game ROOM`)
	assert.equal(await roomKey('k'.repeat(40), 'public', 'battle-gen3ou-1234567890'), '7489ed8804be');
});

test('saving can fail in every way and the battle never hears of it', async () => {
	const broken = { get: async () => { throw new Error('the disk is full'); }, put: () => { throw new Error('the disk is full'); }, del: async () => { throw new Error('no'); },
		keys: async () => { throw new Error('no'); } };
	for (const store of [broken, memory()]) {
		const saver = new Saver({ rules, store, send: () => { throw new Error('the box exploded'); }, onChange: () => { throw new Error('nobody listens'); } });
		saver.configure({ on: true, token: TOKEN });
		const t = performance.now();
		// every entry point returns at once (nothing is awaited by the caller) and never throws
		assert.equal(saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT }), undefined);
		assert.equal(saver.out('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, text: '/choose move 1|2', auto: false, token: null }), undefined);
		assert.equal(saver.advice('b', () => { throw new Error('no facts'); }, { at: 3, rqid: 2, status: 'ok', out: { x: 'not an array' } }), undefined);
		assert.equal(saver.screen('b', facts(), null), undefined);
		assert.equal(saver.poke('b', facts()), undefined);
		assert.equal(saver.in('b', facts(), { lines: null }), undefined);
		assert.ok(performance.now() - t < 50, 'no entry point waits for storage or the box');
		await saver.games.get('b').chain;
		await saver.flush();
		await saver.tidy();
		if (store === broken) assert.match(saver.status('b').text, /Not saving this game: /);
		assert.equal(typeof saver.settled(), 'boolean');
	}
});

test('a piece leaves this browser only when the box answers with the same hash', async () => {
	let answer = () => { throw Object.assign(new Error('the box at … did not answer'), { code: 'network' }); };
	const { saver, store } = make({ send: async (p) => answer(p) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	await done(saver);
	const held = () => [...store.m.keys()].filter((k) => k.startsWith('piece:'));
	assert.equal(held().length, 1);
	assert.match(saver.status('b').text, /Saving this game here \(0\.0 MB wait for the box\)/);
	answer = (p) => ({ game: p.game, piece: p.piece, sha256: 'f'.repeat(64) });
	await saver.flush();
	assert.equal(held().length, 1, 'another hash: the box does not hold these bytes');
	assert.equal(saver.status('b').state, 'stuck');
	saver.stuck.clear();
	answer = () => { throw Object.assign(new Error('this box already holds a different piece 0'), { code: 'differs' }); };
	await saver.flush();
	assert.equal(held().length, 1);
	assert.match(saver.status('b').text, /Saved here, not on the box: this box already holds a different piece 0/);
	saver.stuck.clear();
	const sent = [];
	answer = (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 });
	await saver.flush();
	assert.equal(held().length, 0);
	assert.deepEqual(Object.keys(sent[0]).sort(), ['body', 'game', 'piece', 'prev', 'sha256', 'turn', 'v'], 'the box is sent the piece and nothing else');
	assert.match(saver.status('b').text, /on the box to turn 0/);
});

test('a restarted add-on hears the page\'s events again and records none of them twice', async () => {
	const sent = [];
	const send = async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 });
	const store = memory();
	const page = [{ pseq: 1, lines: INIT }, { pseq: 2, lines: request(2) }];
	const a = make({ store, send }).saver;
	for (const m of page) a.in('b', facts(), { page: 'p', at: m.pseq, c: 1, ...m });
	await done(a);
	const b = make({ store, send }).saver;                 // the core restarted: its memory is gone, the store is not
	for (const m of page) b.in('b', facts(), { page: 'p', at: m.pseq, c: 1, ...m });
	b.out('b', facts(), { page: 'p', pseq: 3, at: 3, c: 1, text: '/choose move 1|2', auto: false, token: 'move spikes' });
	b.in('b', facts(), { page: 'p', pseq: 4, at: 4, c: 1, lines: TURN(2) });
	await done(b);
	const ev = eventsOf(sent);
	assert.deepEqual(ev.map((e) => e.seq), ev.map((_, i) => i));
	assert.deepEqual(ev.map((e) => e.k), ['head', 'in', 'in', 'out', 'in', 'decision']);
	assert.deepEqual(sent.map((p) => [p.piece, p.turn, p.prev === null]), [[0, 0, true], [1, 1, false]]);
	assert.equal(ev[4].lines[1], '|move|p2a: Skarmory|Spikes|p1a: A', 'the nickname learned before the restart is still replaced after it');
	// the page reloads: the server sends the room's log again, as one message, and the game goes on under the same id
	b.in('b', facts(), { page: 'q', pseq: 1, at: 9, c: 1, lines: [...INIT, ...TURN(2)] });
	await done(b);
	const again = eventsOf(sent).slice(ev.length);
	assert.deepEqual(again.map((e) => [e.k, !!e.rejoin]), [['head', true], ['in', true]]);
	assert.equal(new Set(sent.map((p) => p.game)).size, 1);
});

// The public site's page sends the request id as `<number>.<16 hex digits>`. 1.2.2 read only a bare number at the end,
// fell back to "the request that is open", and so also took a late click for an OLDER request as this one's choice.
test('the real site\'s request id: a choice is its request\'s by the number before the dot, and a late click is not this decision\'s', async () => {
	const sent = [];
	const { saver } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: request(4) });
	const out = (pseq, text, token = null) => saver.out('b', facts(), { page: 'p', pseq, at: pseq, c: 1, text, auto: false, token });
	out(3, '/choose move 2|2.0123456789abcdef');                 // a late click for the request before
	out(4, '/choose switch 2|4.fedcba9876543210', 'switch B');
	out(5, '/undo |4.aaaaaaaaaaaaaaaa');
	out(6, '/choose move 1|4.bbbbbbbbbbbbbbbb', 'move spikes');
	saver.in('b', facts(), { page: 'p', pseq: 7, at: 7, c: 1, lines: TURN(2) });
	await done(saver);
	const ev = eventsOf(sent);
	const outs = ev.filter((e) => e.k === 'out');
	assert.deepEqual(outs.map((e) => [e.text, e.rqid, e.rqid_from]), [['/choose move 2|2.0123456789abcdef', 2, 'text'], ['/choose switch 2|4.fedcba9876543210', 4, 'text'],
		['/undo |4.aaaaaaaaaaaaaaaa', 4, 'text'], ['/choose move 1|4.bbbbbbbbbbbbbbbb', 4, 'text']], 'the text is kept exactly as sent; the id is the number');
	const d = ev.find((e) => e.k === 'decision');
	assert.deepEqual(d.choices.map((c) => [c.text, c.outcome]), [['/choose switch 2|4.fedcba9876543210', 'cancelled'], ['/choose move 1|4.bbbbbbbbbbbbbbbb', 'stood']]);
	assert.deepEqual([d.rqid, d.seen, d.final, d.final_text], [4, true, 'move spikes', '/choose move 1|4.bbbbbbbbbbbbbbbb']);
});

test('a request id that cannot be read goes by the open request and says so; a refused undo leaves its choice standing', async () => {
	const sent = [];
	const { saver } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: request(4) });
	const out = (pseq, text, token = null) => saver.out('b', facts(), { page: 'p', pseq, at: pseq, c: 1, text, auto: false, token });
	out(3, '/choose move 1|some-new-form', 'move spikes');
	out(4, '/undo');
	saver.in('b', facts(), { page: 'p', pseq: 5, at: 5, c: 1, lines: ['|error|[Invalid choice] Can\'t undo: A trapped/disabled Pokémon was revealed'] });
	saver.in('b', facts(), { page: 'p', pseq: 6, at: 6, c: 1, lines: ['|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started'] });
	saver.in('b', facts(), { page: 'p', pseq: 7, at: 7, c: 1, lines: TURN(2) });
	await done(saver);
	const ev = eventsOf(sent);
	assert.deepEqual(ev.filter((e) => e.k === 'out').map((e) => [e.rqid, e.rqid_from]), [[4, 'unread'], [4, 'open']]);
	const d = ev.find((e) => e.k === 'decision');
	assert.deepEqual(d.choices.map((c) => c.outcome), ['stood']);
	assert.deepEqual([d.seen, d.final], [true, 'move spikes']);
});

// The owner's marks. "Forfeit, mark inconclusive": the intent is in the store BEFORE anything is pressed (the caller waits
// for the answer); the game mark follows the end, in a piece of its own; the end says how the game ended and by whom.
test('a mark is acknowledged only once it is stored; the game mark is a piece after the end; the end says how the game ended', async () => {
	const sent = [];
	const { saver, store } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: request(2) });
	await done(saver);
	// the intent: answered true, and by then it is in this browser's store (not only in memory)
	assert.equal(await saver.mark('b', facts(), { at: 3, on: 'leave', state: 'intent', rqid: 2, win: 0.31 }), true);
	const open = [...store.m.entries()].find(([k]) => k.startsWith('open:'))[1];
	assert.match(open.events.at(-1), /"k":"mark","t":3,"turn":1,"on":"leave","state":"intent","rqid":2,"win":0\.31/);
	// the owner's forfeit, as the server words it, and the result
	saver.out('b', facts(), { page: 'p', pseq: 3, at: 4, c: 1, text: '/forfeit', auto: false, token: null });
	saver.in('b', facts({ ended: true }), { page: 'p', pseq: 4, at: 5, c: 1, lines: ['|', '|-message|Me forfeited.', '|', '|win|Them'] });
	await done(saver);
	assert.equal(saver.marksAfterEnd('b'), true);
	// the game mark, after the end; then the owner takes it back in the panel; the last one counts
	assert.equal(await saver.mark('b', facts({ ended: true }), { at: 6, on: 'game', mark: 'inconclusive', set: true, by: 'leave', offered: 'forfeit', turn: 1, win: 0.31 }), true);
	assert.equal(await saver.mark('b', facts({ ended: true }), { at: 7, on: 'game', mark: 'inconclusive', set: false, by: 'panel', offered: 'forfeit', turn: 1, win: 0.31 }), true);
	await done(saver);
	await saver.flush();
	const ev = eventsOf(sent);
	assert.deepEqual(ev.map((e) => e.seq), ev.map((_, i) => i), 'numbered on, across the end');
	const end = ev.find((e) => e.k === 'end');
	assert.deepEqual([end.result, end.how, end.by], ['loss', 'forfeit', 'us']);
	const marks = ev.filter((e) => e.k === 'mark');
	assert.deepEqual(marks.map((e) => [e.on, e.state ?? e.set, e.by ?? null, e.turn, e.win]), [['leave', 'intent', null, 1, 0.31], ['game', true, 'leave', 1, 0.31], ['game', false, 'panel', 1, 0.31]]);
	assert.ok(ev.indexOf(marks[1]) > ev.indexOf(end) && ev.indexOf(marks[0]) < ev.indexOf(end));
	// each mark after the end is a piece of its own, chained on the one before
	const tail = sent.slice(-2);
	assert.deepEqual(tail.map((p) => p.body.split('\n').filter(Boolean).length), [1, 1]);
	assert.equal(tail[1].prev, tail[0].sha256);
	assert.equal(tail[0].prev, sent.at(-3).sha256);
	assert.ok(!JSON.stringify(sent).includes('Them'), 'the other player\'s name is in none of it');
});

test('our own forfeit with the room closed: the end is written as that, and the mark still follows it', async () => {
	const sent = [];
	const { saver } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: request(2) });
	assert.equal(await saver.mark('b', facts(), { at: 3, on: 'leave', state: 'intent', rqid: 2, win: 0.4 }), true);
	saver.out('b', facts(), { page: 'p', pseq: 3, at: 4, c: 1, text: '/forfeit', auto: false, token: null });
	// no result ever comes (the room was left): the core says so, and the game mark comes right behind it
	saver.forfeited('b', facts({ ended: true }), { at: 9 });
	const marked = saver.mark('b', facts({ ended: true }), { at: 10, on: 'game', mark: 'inconclusive', set: true, by: 'leave', offered: 'forfeit', turn: 1, win: 0.4 });
	assert.equal(await marked, true);
	await done(saver);
	await saver.flush();
	const ev = eventsOf(sent);
	assert.deepEqual(ev.slice(-3).map((e) => e.k), ['decision', 'end', 'mark']);
	assert.deepEqual(ev.at(-2), { seq: ev.at(-2).seq, k: 'end', t: 9, result: 'loss', turns: 1, decisions: 1, how: 'forfeit', by: 'us', said: false });
	assert.deepEqual([ev.at(-1).on, ev.at(-1).set], ['game', true]);
	// a second "left" (or a late result) changes nothing
	saver.forfeited('b', facts({ ended: true }), { at: 11 });
	await done(saver);
	assert.equal(eventsOf(sent).filter((e) => e.k === 'end').length, 1);
});

test('a mark that cannot be saved is answered false: saving off, a battle that is not recorded, a full store; and it never starts a record', async () => {
	const { saver } = make();
	// no game yet for this battle: a mark does not begin one
	assert.equal(await saver.mark('b', facts(), { at: 1, on: 'leave', state: 'intent', rqid: 2, win: 0.5 }), false);
	assert.equal(saver.games.size, 0);
	// a watched battle
	saver.in('w', facts({ playing: false, side: null }), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	assert.equal(await saver.mark('w', facts({ playing: false, side: null }), { at: 2, on: 'leave', state: 'intent' }), false);
	// saving switched off
	saver.configure({ on: false, token: TOKEN });
	assert.equal(await saver.mark('b', facts(), { at: 1, on: 'game', mark: 'inconclusive', set: true }), false);
	assert.equal(saver.marksAfterEnd('b'), false);
	// the store is full (the box has not taken what is here): nothing more is written, so the answer is no
	const full = make({ cap: 400, send: async () => { throw Object.assign(new Error('away'), { code: 'network' }); } });
	full.saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	await done(full.saver);
	assert.equal(await full.saver.mark('b', facts(), { at: 3, on: 'leave', state: 'intent', rqid: 2, win: 0.5 }), false);
	// an inactivity loss by the other side is said as that
	const sent = [];
	const other = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) }).saver;
	other.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	other.in('b', facts({ ended: true }), { page: 'p', pseq: 2, at: 2, c: 1, lines: ['|', '|-message|Them lost due to inactivity.', '|', '|win|Me'] });
	await done(other);
	const end = eventsOf(sent).find((e) => e.k === 'end');
	assert.deepEqual([end.result, end.how, end.by], ['win', 'inactivity', 'them']);
});

test('when the browser holds as much as it may, nothing more is recorded, nothing held is dropped, and the gap is marked', async () => {
	let up = false;
	const sent = [];
	const { saver, store } = make({ cap: 400, send: async (p) => {
		if (!up) throw Object.assign(new Error('away'), { code: 'network' });
		sent.push(p);
		return { game: p.game, piece: p.piece, sha256: p.sha256 };
	} });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	await done(saver);
	const before = JSON.stringify([...store.m.entries()].filter(([k]) => k.startsWith('piece:')));
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: TURN(2) });
	await done(saver);
	assert.equal(JSON.stringify([...store.m.entries()].filter(([k]) => k.startsWith('piece:'))), before);
	assert.match(saver.status('b').text, /Game saving is paused: 0\.0 MB are waiting for the box/);
	up = true;
	await saver.flush();
	saver.in('b', facts(), { page: 'p', pseq: 3, at: 7, c: 1, lines: TURN(3) });
	await done(saver);
	const ev = eventsOf(sent);
	assert.deepEqual(ev.map((e) => e.k), ['head', 'in', 'gap', 'in']);
	assert.deepEqual(ev[2], { seq: 2, k: 'gap', t: 7, why: 'local cap reached', from_t: 2, to_t: 7 });
});

test('nothing shaped like a room id is stored, whatever hands it over', async () => {
	const sent = [];
	const { saver } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT.slice(0, -1) });
	saver.in('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, lines: request(2) });
	saver.shown('b', facts(), { at: 3, rqid: 2, view: { status: 'ready', id: 'battle-gen3ou-77#0', pick: [] } });
	saver.shown('b', facts(), { at: 4, rqid: 2, view: { status: 'ready', pick: [{ token: 'move surf', p: 0.9 }] } });
	saver.shown('b', facts(), { at: 5, rqid: 2, view: { status: 'ready', pick: [{ token: 'move surf', p: 0.9 }] } });
	saver.in('b', facts(), { page: 'p', pseq: 3, at: 6, c: 1, lines: TURN(2) });
	await done(saver);
	const ev = eventsOf(sent);
	assert.deepEqual(ev.map((e) => e.k), ['head', 'in', 'in', 'gap', 'shown', 'in', 'decision']);
	assert.equal(ev[3].why, 'an event that held a room id (shown)');
	assert.deepEqual(ev[4].view.pick, [{ token: 'move surf', p: 0.9 }], 'what the panel was drawn from, once: the same view again is not saved again');
	assert.ok(!JSON.stringify(sent).includes('battle-gen3ou-77'));
});

test('a decision says what was on screen at the choice that stood: the panel\'s view and whether the tab was in front', async () => {
	const sent = [];
	const { saver } = make({ send: async (p) => (sent.push(p), { game: p.game, piece: p.piece, sha256: p.sha256 }) });
	let pseq = 0;
	const msg = (lines) => saver.in('b', facts(), { page: 'p', pseq: ++pseq, at: pseq, c: 1, lines });
	const out = (text) => saver.out('b', facts(), { page: 'p', pseq: ++pseq, at: pseq, c: 1, text, auto: false, token: null });
	const screen = (rqid, m) => saver.screen('b', facts(), { at: ++pseq, rqid, pick_visible: true, panel: 'full', guess_first: 'off', ...m });
	msg(INIT);
	msg(request(2));
	screen(2, { tab: 'visible' });
	screen(2, { tab: 'visible' });                                        // nothing changed: not written again
	screen(2, { tab: 'hidden', pick_visible: false });                    // the tab alone changed: written
	out('/choose move 1|2');
	out('/undo');
	screen(2, { tab: 'visible', panel: 'simple' });
	out('/choose move 2|2');                                              // the choice that stood
	screen(2, { tab: 'hidden', panel: 'minimised', pick_visible: false }); // after it: not what the choice was made on
	msg(TURN(2));
	msg(request(4));
	out('/choose move 1|4');                                              // nothing was written about the screen for this request
	msg(TURN(3));
	msg(request(6));
	screen(6, { tab: 'battle-gen3ou-77', panel: 'Them' });                // only the words it knows are ever written
	out('/choose move 1|6');
	msg(TURN(4));
	msg(request(8));
	screen(8, { tab: 'hidden', panel: 'minimised', pick_visible: false });
	msg(TURN(5));                                                         // no choice was seen (the timer's)
	await done(saver);
	const ev = eventsOf(sent);
	assert.deepEqual(ev.filter((e) => e.k === 'screen').map((e) => [e.rqid, e.pick_visible, e.panel, e.tab]),
		[[2, true, 'full', 'visible'], [2, false, 'full', 'hidden'], [2, true, 'simple', 'visible'], [2, false, 'minimised', 'hidden'], [6, true, null, null], [8, false, 'minimised', 'hidden']]);
	assert.deepEqual(ev.filter((e) => e.k === 'decision').map((d) => [d.rqid, d.seen, d.panel, d.tab, d.pick_visible_at_choice]),
		[[2, true, 'simple', 'visible', true], [4, true, null, null, false], [6, true, null, null, true], [8, false, null, null, null]]);
	assert.ok(!JSON.stringify(sent).includes('battle-gen3ou-77'));
});

test('only the owner\'s own games: nothing of a watched battle, of the demo\'s Watch scene, or with saving off', async () => {
	for (const [what, f, cfg] of [['watched', facts({ playing: false, side: null }), {}], ['the Watch scene', facts({ watch: true }), {}],
		['over when first seen', facts({ playing: null, side: null, name: null, ended: true }), {}], ['off', facts(), { on: false, token: TOKEN }],
		['no token', facts(), { on: true, token: '' }]]) {
		const { saver, store } = make();
		if (cfg.token !== undefined) saver.configure(cfg);
		saver.in('b', f, { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
		saver.in('b', f, { page: 'p', pseq: 2, at: 2, c: 1, lines: TURN(2) });
		await saver.games.get('b')?.chain;
		await saver.flush();
		assert.deepEqual([...store.m.keys()], [], what);
		assert.equal(saver.status('b'), null, what);
	}
	// a choice the add-on sent itself ends the recording there
	const { saver, store } = make({ send: async () => { throw Object.assign(new Error('away'), { code: 'network' }); } });
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: [...INIT.slice(0, -1)] });
	saver.out('b', facts(), { page: 'p', pseq: 2, at: 2, c: 1, text: '/choose move 1|2', auto: true, token: null });
	saver.in('b', facts(), { page: 'p', pseq: 3, at: 3, c: 1, lines: TURN(2) });
	await done(saver);
	assert.deepEqual([...store.m.keys()].filter((k) => k.startsWith('piece:')), []);
});

test('a finished game counts as saved only once its last turn is in this browser\'s store', async () => {
	const store = memory();
	let release = null;
	const put = store.put;
	store.put = (k, v) => (k.startsWith('piece:') && v.piece === 1 ? new Promise((ok) => {
		release = () => put(k, v).then(ok);
	}) : put(k, v));
	const { saver } = make({ store, send: async () => { throw Object.assign(new Error('away'), { code: 'network' }); } });
	assert.equal(saver.settled(), true);
	saver.in('b', facts(), { page: 'p', pseq: 1, at: 1, c: 1, lines: INIT });
	await saver.games.get('b').chain;
	assert.equal(saver.settled(), true);
	saver.in('b', facts({ ended: true }), { page: 'p', pseq: 2, at: 2, c: 1, lines: ['|', '|win|Me'] });
	assert.equal(saver.settled(), false, 'told, not yet stored');
	for (let i = 0; i < 20 && !release; i++) await new Promise((r) => setTimeout(r, 5));
	assert.equal(saver.settled(), false, 'the last turn is still being written');
	release();
	await saver.games.get('b').chain;
	assert.equal(saver.settled(), true);
	assert.ok(store.m.has('piece:' + [...store.m.keys()].find((k) => k.startsWith('piece:')).split(':')[1] + ':000001'));
	// held for the box or not, it is in the browser: saved
	assert.equal(saver.status('b').text, 'Game saved here; the box has not taken it yet');
});

test('how many battles are open: a finished one is not, and anything unsure is', () => {
	const tab = {};
	const pages = new Set([tab]);
	const b = (session, page = tab) => ({ page, session });
	assert.equal(liveCount([b({ ended: true })], pages), 0);
	assert.equal(liveCount([b({ ended: true }), b({ ended: false }), b(null), b({ playing: false }), b({ dead: 'the reader refused' }), b({ lost: true })], pages), 5);
	assert.equal(liveCount([b({ ended: false }, {})], pages), 0, 'its tab has closed');
});

// ---------------------------------------------------------------------------------------------- the update helper's question
const HELPER = 'appegkhdoodcdmbimiekkkeejdbfegak';
function background({ offscreen = true, core = { live: 2, saved: true, room: 'battle-gen3ou-1', token: 'secret' } } = {}) {
	const external = [];
	const asked = [];
	const on = () => ({ addListener() {} });
	const chrome = { runtime: { onMessage: on(), onInstalled: on(), onStartup: on(), onMessageExternal: { addListener: (f) => external.push(f) },
		getContexts: async () => (offscreen ? [{}] : []), sendMessage: async (m) => (asked.push(m), core), getURL: (x) => x, openOptionsPage() {} },
	action: { onClicked: on() }, offscreen: { createDocument: async () => {} } };
	vm.runInNewContext(fs.readFileSync(new URL('../extension/background.js', import.meta.url), 'utf8'), { chrome, Object, Number, Promise });
	assert.equal(external.length, 1);
	const ask = async (msg, id) => {
		const replies = [];
		const kept = external[0](msg, { id }, (r) => replies.push(JSON.parse(JSON.stringify(r))));
		await new Promise((r) => setTimeout(r, 20));
		return { kept, replies };
	};
	return { ask, asked };
}

test('the update helper is told two values and nothing else; nobody else is told anything', async () => {
	const { ask, asked } = background();
	assert.deepEqual(await ask({ t: 'battles' }, HELPER), { kept: true, replies: [{ live: 2, saved: true }] }, 'no room, no token, whatever the core said');
	assert.deepEqual(JSON.parse(JSON.stringify(asked)), [{ t: 'battles?' }]);
	for (const [msg, id] of [[{ t: 'battles' }, 'a'.repeat(32)], [{ t: 'battles' }, undefined], ['dev-reload', HELPER], [{ t: 'dev-reload' }, HELPER], [{ t: 'battles', more: 1 }, HELPER],
		[null, HELPER], [{ t: 'state' }, HELPER]]) {
		assert.deepEqual(await ask(msg, id), { kept: false, replies: [] }, `${JSON.stringify(msg)} from ${id}: not answered and not held, so another listener may`);
	}
	assert.equal(asked.length, 1, 'the core is not even asked');
	assert.deepEqual((await background({ offscreen: false }).ask({ t: 'battles' }, HELPER)).replies, [], 'no core running: no answer');
	assert.deepEqual((await background({ core: { live: 0, saved: false } }).ask({ t: 'battles' }, HELPER)).replies, [{ live: 0, saved: false }]);
	assert.deepEqual((await background({ core: null }).ask({ t: 'battles' }, HELPER)).replies, []);
	assert.deepEqual((await background({ core: { live: 'many', saved: true } }).ask({ t: 'battles' }, HELPER)).replies, []);
});
