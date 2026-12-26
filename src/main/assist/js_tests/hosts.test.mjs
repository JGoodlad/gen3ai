// Where a game is played, and the test games kept apart (add-on 1.4.1): the head's two hosts and nothing more of the
// address; `where` in its four cases; a game on Showdown saved exactly as before, to the owner's route only; any other
// game not recorded at all unless "save other games too" is on, and then only ever sent to `/v1/save/other`, with an
// allowance, a trip to the box and counts of its own, so that test games waiting for days never pause, delay or fail a
// real one. `saved_games_test.py` is the box's half.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import '../extension/health.js';
import { runChecks } from '../extension/checks.js';
import { cleanHost, hostOf, isShowdown, placeOf, Saver, sender, sha256 } from '../extension/save.js';

const H = globalThis.Gen3Health;
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const rules = tables.save;
const LIST = rules.hosts;
const TOKEN = 'k'.repeat(40);
const BOX = 'http://192.168.1.50:9371';
const SHOWDOWN = { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' };
const BENCH = { page: 'localhost--9745.psim.us', server: 'localhost' };
/** What the 1.2.2 box takes as a head's keys (`saved_games.HEAD_KEYS` at fd8172ee8): any other key and it refuses the piece. */
const HEAD_KEYS_122 = ['seq', 'k', 't', 'v', 'model', 'where', 'side', 'name', 'rated', 'format', 'team', 'versions', 'backend', 'joined_at_turn', 'settings', 'rejoin'];

const INIT = (t = 100) => ['|init|battle', '|title|Me vs. Them', '|j|☆Them', `|t:|${t}`, '|player|p1|Me|1|', '|player|p2|Them|2|1500', '|',
	'|switch|p1a: A|Swampert, M|100/100', '|switch|p2a: Nick|Skarmory, F|100/100', '|turn|1'];
const request = (rqid) => [`|request|${JSON.stringify({ rqid, active: [{}], side: { name: 'Me' } })}`];
const TURN = (n) => ['|', '|move|p2a: Nick|Spikes|p1a: A', '|-sidestart|p1: Me|Spikes', '|upkeep', `|turn|${n}`];
const WIN = ['|', '|win|Me'];

function memory() {
	const m = new Map();
	return { m, get: async (k) => structuredClone(m.get(k)), put: async (k, v) => void m.set(k, structuredClone(v)), del: async (k) => void m.delete(k), keys: async () => [...m.keys()] };
}
/** What the core says of a battle (`core.js` `factsOf`): on Showdown, unless told otherwise. */
const facts = (more = {}) => () => ({ side: 'p1', name: 'Me', playing: true, ended: false, watch: false, server: 'public', where: 'public', hosts: SHOWDOWN, room: 'battle-gen3ou-77',
	rated: false, format: 'gen3ou', team: null, backend: 'box', versions: { addon: 'test' }, settings: { simple: false, guess_first: false }, ...more });
const bench = (more = {}) => facts({ server: 'localhost:9745', where: 'local', hosts: BENCH, room: 'battle-gen3ou-88', ...more });
const eventsOf = (pieces) => pieces.flatMap((p) => p.body.split('\n').filter(Boolean).map((x) => JSON.parse(x)));

/**
 * A box behind the core's own sender (`save.js` `sender`, as `core.js` builds it): every request it is sent, by route.
 * `old`: the 1.2.2 service, which has ONE route (`/v1/save`) and answers anything else 404 `route` (`service.py` at
 * fd8172ee8: `route = svc.routes.get(self.path)` / `raise ApiError(404, "route", "no such route")`).
 */
function box({ old = false } = {}) {
	const b = { calls: [], old };
	const call = async (base, path, piece) => {
		b.calls.push({ base, path, game: piece.game, piece: piece.piece, sha256: piece.sha256, prev: piece.prev, body: piece.body });
		if (path !== '/v1/save' && b.old) throw Object.assign(new Error('no such route'), { code: 'route' });
		return { game: piece.game, piece: piece.piece, sha256: piece.sha256 };
	};
	const to = { bases: () => [BOX], call };
	b.send = sender('/v1/save', to);
	b.sendOther = sender('/v1/save/other', to);
	b.on = (path) => b.calls.filter((c) => c.path === path);
	return b;
}
function make({ store = memory(), b = box(), others = false, cap, otherCap } = {}) {
	const saver = new Saver({ rules, store, send: b.send, sendOther: b.sendOther, now: () => 5000, ...(cap ? { cap } : {}), ...(otherCap ? { otherCap } : {}) });
	saver.configure({ on: true, token: TOKEN, others });
	return { saver, store, b };
}
const settle = async (saver, ...keys) => {
	for (const k of keys) await saver.games.get(k)?.chain;
	await saver.flush();
};
/** One whole game, step by step: `look` is called after every step with the battle's status. */
async function play(saver, key, info, { t = 100, turns = 3, look = () => {} } = {}) {
	const f = (more = {}) => () => ({ ...info(), ...more });
	let n = 0;
	const step = async (fn) => {
		fn();
		await settle(saver, key);
		look(saver.status(key));
	};
	await step(() => saver.in(key, f(), { page: key, pseq: ++n, at: n, c: 1, lines: INIT(t) }));
	for (let turn = 1; turn <= turns; turn++) {
		await step(() => saver.in(key, f(), { page: key, pseq: ++n, at: n, c: 1, lines: request(turn * 2) }));
		await step(() => saver.out(key, f(), { page: key, pseq: ++n, at: n, c: 1, text: `/choose move 1|${turn * 2}`, auto: false, token: 'move surf' }));
		await step(() => saver.in(key, f(), { page: key, pseq: ++n, at: n, c: 1, lines: TURN(turn + 1) }));
	}
	await step(() => saver.in(key, f({ ended: true }), { page: key, pseq: ++n, at: n, c: 1, lines: WIN }));
}
/** The box's own check of one game's chain (`saved_games.Saver._save`): numbered on, each piece on the one before. */
async function whole(pieces) {
	for (const [i, p] of pieces.entries()) {
		assert.equal(p.piece, i);
		assert.equal(p.prev, i ? pieces[i - 1].sha256 : null, `piece ${i} follows piece ${i - 1}`);
		assert.equal(await sha256(p.body), p.sha256);
	}
	const ev = eventsOf(pieces);
	assert.deepEqual(ev.map((e) => e.seq), ev.map((_, i) => i));
	return ev;
}

test('the head carries the page\'s host and the game connection\'s host, and nothing more of the address', async () => {
	// the core hands over host names only (`hostOf` of the page's address, the connection's host); anything else is null
	assert.equal(hostOf('https://play.pokemonshowdown.com/battle-gen3ou-1234567890?x=1#top'), 'play.pokemonshowdown.com');
	assert.equal(hostOf('http://localhost--9745.psim.us:8080/'), 'localhost--9745.psim.us');
	assert.equal(hostOf('http://[::1]:9745/'), '[::1]');
	assert.equal(hostOf('not an address'), null);
	assert.equal(hostOf(undefined), null);
	for (const bad of ['sim3.psim.us:443', 'https://sim3.psim.us', 'sim3.psim.us/showdown', 'battle-gen3ou-1 x', '', null, 7]) assert.equal(cleanHost(bad), null, String(bad));
	assert.equal(cleanHost('SIM3.PSIM.US.'), 'sim3.psim.us');
	const b = box();
	const { saver } = make({ b });
	// what a careless core might hand over: an address with a port, a path and the room. Only host names reach the head.
	await play(saver, 'b', facts({ hosts: { page: 'play.pokemonshowdown.com', server: 'sim3.psim.us' } }));
	const head = eventsOf(b.on('/v1/save')).find((e) => e.k === 'head');
	assert.deepEqual(head.settings, { simple: false, guess_first: false, hosts: SHOWDOWN });
	assert.ok(Object.keys(head).every((k) => HEAD_KEYS_122.includes(k)), `a key the 1.2.2 box refuses: ${Object.keys(head)}`);
	const b2 = box();
	const { saver: s2 } = make({ b: b2, others: true });
	await play(s2, 'x', bench({ hosts: { page: 'https://localhost--9745.psim.us:443/battle-gen3ou-88', server: 'localhost:9745' } }));
	const head2 = eventsOf(b2.on('/v1/save/other')).find((e) => e.k === 'head');
	assert.deepEqual(head2.settings.hosts, { page: null, server: null }, 'anything that is not a bare host name is not written');
	assert.doesNotMatch(JSON.stringify(head2), /9745\/|:443|https|battle-gen3ou-88/);
});

test('where a game is played: the demo, a server of ours, Showdown (both hosts), anything else', () => {
	assert.equal(placeOf({ demo: true, ours: true, ...SHOWDOWN }, LIST), 'demo');
	assert.equal(placeOf({ ours: true, ...BENCH }, LIST), 'local');
	assert.equal(placeOf({ ...SHOWDOWN }, LIST), 'public');
	assert.equal(placeOf({ page: 'PLAY.pokemonshowdown.com', server: 'sim3.psim.us' }, LIST), 'public');
	// one host alone is not Showdown: a third-party server's page on psim.us, Showdown's page on another server, a moved host
	assert.equal(placeOf({ page: 'someserver.psim.us', server: 'someserver.example' }, LIST), 'other');
	assert.equal(placeOf({ page: 'play.pokemonshowdown.com', server: 'sim4.psim.us' }, LIST), 'other');
	assert.equal(placeOf({ page: 'play2.pokemonshowdown.com', server: 'sim3.psim.us' }, LIST), 'other');
	assert.equal(placeOf({ page: null, server: 'sim3.psim.us' }, LIST), 'other', 'a page whose host is not known is not Showdown');
	assert.equal(placeOf({ page: 'sim3.psim.us', server: 'play.pokemonshowdown.com' }, LIST), 'other', 'each host in its own role');
	assert.equal(isShowdown(SHOWDOWN, LIST), true);
	assert.deepEqual(LIST, { page: ['play.pokemonshowdown.com'], server: ['sim3.psim.us'] }, 'the list as Showdown\'s client published it on 2026-12-25');
});

test('a game on Showdown is saved exactly as before: the owner\'s route, the same pieces, the same events', async () => {
	const b = box();
	const { saver, store } = make({ b, others: true });
	const states = [];
	await play(saver, 'b', facts(), { turns: 2, look: (s) => states.push(s.state) });
	assert.equal(b.on('/v1/save/other').length, 0, 'nothing of a real game goes to the test games\' route');
	const sent = b.on('/v1/save');
	const ev = await whole(sent);
	// (the pieces as `save.test.mjs` expects them since 1.3.0: one at the start, one a turn, the last with the end)
	assert.deepEqual(ev.map((e) => e.k), ['head', 'in', 'in', 'out', 'in', 'decision', 'in', 'out', 'in', 'decision', 'in', 'end']);
	assert.deepEqual(sent.map((p) => p.piece), [0, 1, 2, 3]);
	const { hosts, ...settings } = ev[0].settings;
	assert.deepEqual(hosts, SHOWDOWN);
	assert.deepEqual({ ...ev[0], settings }, { seq: 0, k: 'head', t: 1, v: 1, where: 'public', side: 'p1', name: 'Me', model: null, rated: false, format: 'gen3ou', team: null,
		versions: { addon: 'test' }, backend: 'box', joined_at_turn: 1, settings: { simple: false, guess_first: false } });
	assert.ok(states.every((s) => ['saving', 'saved'].includes(s)), states.join(' '));
	assert.equal(states.at(-1), 'saved');
	// (what stays of a finished game: its record, and its look-back copy; no piece waits)
	assert.deepEqual([...store.m.keys()].map((k) => k.split(':')[0]).sort(), ['done', 'look'], 'nothing waits in this browser');
	assert.equal(store.m.get([...store.m.keys()].find((k) => k.startsWith('done:'))).kind, undefined, 'a real game\'s record says no kind, as before');
});

test('a game that is not on Showdown, with the setting off: nothing recorded, no request at all, and the panel says why', async () => {
	const b = box();
	const { saver, store } = make({ b });
	const said = [];
	await play(saver, 'x', bench(), { look: (s) => said.push(s) });
	assert.deepEqual(b.calls, [], 'not one request');
	assert.deepEqual([...store.m.keys()], [], 'not one key in this browser\'s store');
	assert.ok(said.every((s) => s.state === 'notsaved' && s.kind === 'other' && s.text === 'not saved: not a game on Showdown'), JSON.stringify(said[0]));
	const st = await saver.state();
	assert.deepEqual([st.pieces, st.pending, st.other.pieces, st.other.pending, st.box, st.other.box], [0, 0, 0, 0, null, null]);
	assert.equal(await saver.mark('x', bench(), { at: 99, on: 'leave', state: 'intent', rqid: 2, win: 0.5 }), false, 'a mark cannot start a record either');
	// a third-party server's page on psim.us, and a Showdown page whose game server moved: the same
	for (const hosts of [{ page: 'someserver.psim.us', server: 'someserver.example' }, { page: 'play.pokemonshowdown.com', server: 'sim4.psim.us' }]) {
		await play(saver, hosts.server, facts({ where: 'other', hosts }));
		assert.equal(saver.status(hosts.server).text, 'not saved: not a game on Showdown');
	}
	// a page that says `public` with hosts that are not both listed is not saved as the owner's either
	await play(saver, 'liar', facts({ hosts: { page: 'play.pokemonshowdown.com', server: 'evil.example' } }));
	assert.equal(saver.status('liar').state, 'notsaved');
	assert.deepEqual(b.calls, []);
});

test('with the setting on, a test game is recorded and sent ONLY to the test games\' route', async () => {
	const b = box();
	const { saver, store } = make({ b, others: true });
	const said = [];
	await play(saver, 'x', bench(), { look: (s) => said.push(s) });
	const id = saver.gameOf('x');
	assert.match(id, /^[0-9a-f]{20}$/);
	// the test that fails on any request to the owner's route for such a game
	assert.deepEqual(b.on('/v1/save'), [], 'a test game reached the owner\'s route');
	assert.ok(b.calls.every((c) => c.path === '/v1/save/other' && c.game === id));
	const ev = await whole(b.on('/v1/save/other'));
	assert.deepEqual([ev[0].where, ev[0].settings.hosts, ev.at(-1).k], ['local', BENCH, 'end']);
	assert.ok(said.every((s) => s.kind === 'other' && ['saving', 'saved'].includes(s.state)), JSON.stringify(said));
	assert.equal(said.at(-1).text, 'Test game saved on the box, with the test games');
	assert.deepEqual([...store.m.keys()].sort(), [`done:${id}`, `look:${id}`], 'its record and its look-back copy: no piece waits');
	assert.equal(store.m.get(`done:${id}`).kind, 'other');
	// its mark after the end is a test game's piece too, after a restart of the add-on as well
	const again = new Saver({ rules, store, send: b.send, sendOther: b.sendOther, now: () => 6000 });
	again.configure({ on: true, token: TOKEN, others: true });
	await again.ready;
	assert.equal(await again.markEnded(id, { at: 7, on: 'game', mark: 'inconclusive', set: true, by: 'panel', offered: 'forfeit', turn: 3, win: 0.2 }), true);
	await again.flush();
	assert.deepEqual(b.on('/v1/save'), []);
	assert.equal(b.on('/v1/save/other').at(-1).game, id);
});

test('the 1.2.2 box answers the test games\' route 404: they wait, and a real game played meanwhile and after is saved at once and whole', async () => {
	const b = box({ old: true });
	const { saver, store } = make({ b, others: true });
	const real = [];
	// a test game first, still going, then a real game beside it, then another real game after the test game ended
	saver.in('x', bench(), { page: 'x', pseq: 1, at: 1, c: 1, lines: INIT(50) });
	saver.in('x', bench(), { page: 'x', pseq: 2, at: 2, c: 1, lines: request(2) });
	saver.in('x', bench(), { page: 'x', pseq: 3, at: 3, c: 1, lines: TURN(2) });
	await settle(saver, 'x');
	await play(saver, 'r1', facts({ room: 'battle-gen3ou-1' }), { t: 200, look: (s) => real.push(s) });
	await play(saver, 'x2', bench({ room: 'battle-gen3ou-89' }), { t: 300 });
	await play(saver, 'r2', facts({ room: 'battle-gen3ou-2' }), { t: 400, look: (s) => real.push(s) });
	// every real status at every step: never paused, failing, stuck or waiting, and it never says a word of test games
	assert.ok(real.every((s) => ['saving', 'saved'].includes(s.state) && !s.kind && !/test/i.test(s.text)), JSON.stringify(real.find((s) => !['saving', 'saved'].includes(s.state))));
	assert.equal(saver.status('r1').text, 'Game saved on the box');
	for (const key of ['r1', 'r2']) {
		const id = saver.gameOf(key);
		const ev = await whole(b.on('/v1/save').filter((c) => c.game === id));
		assert.deepEqual([ev[0].k, ev.at(-1).k], ['head', 'end'], `${key} is on the box whole`);
	}
	const st = await saver.state();
	assert.deepEqual([st.pieces, st.pending, st.box, st.failed, st.stuck], [0, 0, null, null, 0], 'the real counts know nothing of the test games');
	assert.ok(st.other.pieces > 0 && st.other.pending > 0 && st.other.box === 'no such route');
	assert.equal(saver.status('x2').state, 'waiting');
	assert.match(saver.status('x2').text, /box has not taken it yet \(no such route\)/);
	assert.equal(saver.status('x').text, 'Saving this test game here: the box does not take test games yet (no such route)');
	assert.ok([...store.m.keys()].every((k) => !k.startsWith('piece:') && !k.startsWith('open:')), 'no test game under a real game\'s keys');
	// the old box was asked for the test games' route, never handed a test game on its one route
	const tests = new Set([saver.gameOf('x'), saver.gameOf('x2')]);
	assert.ok(b.on('/v1/save').every((c) => !tests.has(c.game)));
	// the box is updated: what waited goes, to the test games' route only, and the real side is as it was
	b.old = false;
	await saver.flush();
	assert.deepEqual([(await saver.state()).other.pieces, saver.otherBox], [0, null], 'every test piece that waited is on the box');
	assert.deepEqual(new Set(b.on('/v1/save/other').map((c) => c.game)), tests);
	assert.ok(b.on('/v1/save').every((c) => !tests.has(c.game)));
});

test('the test games\' allowance full: further test games are not recorded, and a real game is untouched', async () => {
	// the real allowance is SMALLER than what the test games hold: shared counts would pause the real game at once
	const b = box({ old: true });
	const { saver, store } = make({ b, others: true, cap: 3000, otherCap: 3000 });
	let k = 0;
	while (saver.otherPending < 3000 && k < 40) await play(saver, `t${++k}`, bench({ room: `battle-gen3ou-9${k}` }), { t: 1000 + k, turns: 1 });
	assert.ok(saver.otherPending >= 3000 && saver.otherPending > saver.cap, 'the test games hold more than the real allowance');
	const held = [...store.m.keys()].length;
	await play(saver, 'late', bench({ room: 'battle-gen3ou-70' }), { t: 7000 });
	assert.deepEqual(saver.status('late'), { state: 'notsaved', kind: 'other', text: 'not saved: test games fill their room in this browser' });
	assert.equal([...store.m.keys()].length, held, 'nothing of the further test game was stored');
	const real = [];
	await play(saver, 'r', facts(), { t: 8000, turns: 3, look: (s) => real.push(s.state) });
	assert.ok(real.every((s) => ['saving', 'saved'].includes(s)), real.join(' '));
	const ev = await whole(b.on('/v1/save'));
	assert.deepEqual([ev[0].k, ev.at(-1).k, ev.filter((e) => e.k === 'gap').length], ['head', 'end', 0], 'the real game is whole, with no gap');
	assert.deepEqual(b.on('/v1/save').map((c) => c.game).filter((g, i, a) => a.indexOf(g) === i), [saver.gameOf('r')]);
	const st = await saver.state();
	assert.deepEqual([st.pieces, st.pending, st.box], [0, 0, null]);
	assert.equal(st.other.pending >= st.other.cap, true);
	// and the same after a restart of the add-on: the stored pieces know which kind they are
	const again = new Saver({ rules, store, send: b.send, sendOther: b.sendOther, cap: 3000, otherCap: 3000, now: () => 6000 });
	again.configure({ on: true, token: TOKEN, others: true });
	await again.ready;
	assert.deepEqual([again.pending, again.otherPending], [0, saver.otherPending]);
	const before = b.on('/v1/save').length;
	await again.flush();
	assert.equal(b.on('/v1/save').length, before, 'a restarted add-on offers the owner\'s route no test game');
	await play(again, 'late2', bench({ room: 'battle-gen3ou-71' }), { t: 9000 });
	assert.equal(again.status('late2').state, 'notsaved');
	const real2 = [];
	await play(again, 'r2', facts({ room: 'battle-gen3ou-72' }), { t: 9500, look: (s) => real2.push(s.state) });
	assert.ok(real2.every((s) => ['saving', 'saved'].includes(s)), real2.join(' '));
	assert.deepEqual([(await again.state()).pieces, (await again.state()).box], [0, null]);
	// once the box takes test games, they go to their own route, and the allowance is free again
	b.old = false;
	await again.flush();
	assert.equal(again.otherPending, 0);
	assert.ok(b.on('/v1/save/other').length > 0 && b.on('/v1/save').every((c) => [saver.gameOf('r'), again.gameOf('r2')].includes(c.game)));
});

test('a test game\'s failure is said of test games only: a real game beside it still saves and says nothing of it', async () => {
	const b = box();
	const store = memory();
	const { saver } = make({ b, store, others: true });
	saver.in('x', bench(), { page: 'x', pseq: 1, at: 1, c: 1, lines: INIT(5) });
	saver.in('x', bench(), { page: 'x', pseq: 2, at: 2, c: 1, lines: request(2) });
	await settle(saver, 'x');
	// the box refuses this test game for good (another hash, a refusal of its own): it is stuck, the real side is not
	b.sendOther = null;
	saver.sendOther = async () => { throw Object.assign(new Error('a game on Showdown is the owner\'s'), { code: 'showdown' }); };
	saver.in('x', bench(), { page: 'x', pseq: 3, at: 3, c: 1, lines: TURN(2) });
	await settle(saver, 'x');
	assert.equal(saver.status('x').state, 'stuck');
	const real = [];
	await play(saver, 'r', facts(), { t: 600, look: (s) => real.push(s.state) });
	assert.ok(real.every((s) => ['saving', 'saved'].includes(s)), real.join(' '));
	assert.deepEqual([(await saver.state()).stuck, (await saver.state()).other.stuck], [0, 1]);
	// switched off: the test game being recorded stops; what it stored stays for the box
	saver.configure({ on: true, token: TOKEN, others: false });
	saver.in('x', bench(), { page: 'x', pseq: 4, at: 4, c: 1, lines: TURN(3) });
	await settle(saver, 'x');
	assert.equal(saver.games.get('x').dead, true);
});

// ---------------------------------------------------------------------------------------------- "Ready" on the home screen
function check({ page, saveOthers = false, other = {}, otherRoute = 'shape', saving = {} } = {}) {
	const posts = [];
	return runChecks({ version: '1.4.1', cfg: { url: BOX, token: 't'.repeat(40), saveGames: true, saveOthers }, mode: 'box', now: () => 1000, page,
		bases: () => [BOX], otherBases: () => [BOX], model: async () => ({ name: 'M', sha256: 'a'.repeat(64), best: true }), kept: () => ({}), fetching: () => null,
		saving: async () => ({ pieces: 0, pending: 0, cap: 64 << 20, box: null, failed: null, stuck: 0, ...saving,
			other: { on: saveOthers, pieces: 0, pending: 0, cap: 4 << 20, box: null, failed: null, stuck: 0, ...other } }),
		halt: () => null, last: async () => null, hello: async () => ({ ok: true }), flush: async () => {},
		post: async (base, path, body) => {
			posts.push(path);
			const code = path === '/v1/save' ? 'shape' : otherRoute;
			return { ok: false, code, message: code === 'route' ? 'no such route' : `the box said ${code}` };
		} }).then((data) => ({ data, posts, m: H.line(data, 1000, { version: '1.4.1', asked: 1000 }) }));
}
const item = (m, key) => m.items.find((it) => it.key === key) ?? null;

test('"Ready" on Showdown\'s own page is as before; on any other page it is amber and says why its games are not saved', async () => {
	const sd = await check({ page: { host: 'play.pokemonshowdown.com', showdown: true } });
	assert.deepEqual([sd.m.tone, sd.m.line, item(sd.m, 'where'), item(sd.m, 'other')], ['ok', 'Ready', null, null]);
	assert.deepEqual(sd.posts, ['/v1/save'], 'with the setting off the test games\' route is never asked');
	const off = await check({ page: { host: 'localhost--9745.psim.us', showdown: false } });
	assert.equal(off.m.tone, 'warn');
	assert.equal(off.m.line, 'Advice works; games on this page are not saved: localhost--9745.psim.us is not one of Showdown\'s own.');
	assert.deepEqual(item(off.m, 'where'), { key: 'where', tone: 'warn', text: 'Games on this page are not saved: localhost--9745.psim.us is not one of Showdown\'s own', age: null });
	assert.equal(item(off.m, 'save').tone, 'ok', 'saving itself is fine: the box takes the owner\'s games');
	const moved = await check({ page: { host: null, showdown: false } });
	assert.equal(moved.m.line, 'Advice works; games on this page are not saved: its address is not one of Showdown\'s own.');
	// the demo's page alone is green: that its games are not saved is the rule there, not a fault; with the setting on
	// it reads as any page whose games are test games
	const demo = await check({ page: { host: '192.168.1.50', demo: true, showdown: false } });
	assert.deepEqual([demo.m.tone, demo.m.line, demo.m.short], ['ok', 'Ready. Demo games are not saved.', 'Ready']);
	assert.deepEqual(item(demo.m, 'where'), { key: 'where', tone: 'off', text: 'Demo games are not saved', age: null });
	const tests = await check({ page: { host: '192.168.1.50', demo: true, showdown: false }, saveOthers: true });
	assert.deepEqual([tests.m.tone, tests.m.line, item(tests.m, 'where').tone], ['ok', 'Ready', 'off']);
	assert.match(item(tests.m, 'where').text, /^Games on this page are saved as test games, apart from yours/);
});

test('with "save other games too": grey lines, apart; "Ready" stays green for real saving, and test turns that wait are said', async () => {
	const here = await check({ page: { host: 'localhost--9745.psim.us', showdown: false }, saveOthers: true });
	assert.deepEqual([here.m.tone, here.m.line], ['ok', 'Ready']);
	assert.deepEqual(here.posts.sort(), ['/v1/save', '/v1/save/other']);
	assert.deepEqual(item(here.m, 'where'), { key: 'where', tone: 'off', age: null,
		text: 'Games on this page are saved as test games, apart from yours (localhost--9745.psim.us is not one of Showdown\'s own): the box takes them, into its folder for test games' });
	// the 1.2.2 box: no route for them, and turns wait in this browser
	const old = await check({ page: { host: 'localhost--9745.psim.us', showdown: false }, saveOthers: true, otherRoute: 'route', other: { pieces: 3, pending: 9000, box: 'no such route' } });
	assert.deepEqual([old.m.tone, old.m.line, item(old.m, 'where').tone], ['ok', 'Ready', 'off']);
	assert.match(item(old.m, 'where').text, /: 3 test turns wait in this browser: no such route$/);
	const none = await check({ page: { host: 'localhost--9745.psim.us', showdown: false }, saveOthers: true, otherRoute: 'route' });
	assert.match(item(none.m, 'where').text, /: the box does not take test games yet \(no such route\), so they will wait in this browser$/);
	// on Showdown's page: one grey line for the test turns that wait, and the real saving item untouched
	const sd = await check({ page: { host: 'play.pokemonshowdown.com', showdown: true }, saveOthers: true, otherRoute: 'route', other: { pieces: 1, pending: 900, box: 'no such route' } });
	assert.deepEqual([sd.m.tone, sd.m.line, item(sd.m, 'save').tone, item(sd.m, 'where')], ['ok', 'Ready', 'ok', null]);
	assert.deepEqual(item(sd.m, 'other'), { key: 'other', tone: 'off', age: null, text: 'Test games are saved apart from yours: 1 test turn wait in this browser: no such route' });
	const full = await check({ page: { host: 'play.pokemonshowdown.com', showdown: true }, saveOthers: true, otherRoute: 'route', other: { pieces: 40, pending: 4 << 20 } });
	assert.deepEqual([full.m.tone, item(full.m, 'other').tone], ['ok', 'off']);
	assert.match(item(full.m, 'other').text, /test games fill their room in this browser \(40 test turns wait there\), so no more are saved until the box takes them/);
	assert.equal(full.data.save.pieces, 0, 'the real count holds no test turn');
});

// ---------------------------------------------------------------------------------------------- the panel's foot
test('the foot: "not saved: not a game on Showdown" in grey, test games in grey, real faults in amber', () => {
	const page = { document: { createElement: (t) => ({ tag: t, kids: [], attrs: {}, className: '', style: {}, append(...k) { this.kids.push(...k); }, setAttribute(k, v) { this.attrs[k] = v; }, addEventListener() {} }) }, console };
	page.globalThis = page;
	for (const f of ['numbers.js', 'rules.js', 'health.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);
	const p = new page.Gen3Panel({});
	const foot = (sv) => {
		const e = p.saving(sv);
		return { cls: e.className, kind: e.attrs['data-kind'] ?? null, label: e.kids.join(''), title: e.attrs.title };
	};
	const not = foot({ state: 'notsaved', kind: 'other', text: 'not saved: not a game on Showdown' });
	assert.deepEqual([not.cls, not.kind, not.label], ['sv notsaved', 'other', 'not saved: not a game on Showdown']);
	assert.match(not.title, /^Not saved: not a game on Showdown\. Only your games on Showdown \(play\.pokemonshowdown\.com\) are saved to your box/);
	assert.deepEqual(Object.values(foot({ state: 'waiting', kind: 'other', text: 'x' })).slice(0, 3), ['sv waiting', 'other', 'test game waits here']);
	assert.deepEqual(Object.values(foot({ state: 'saving', text: 'Saving this game' })).slice(0, 3), ['sv saving', null, 'saving']);
	assert.deepEqual(Object.values(foot({ state: 'paused', text: 'x' })).slice(0, 3), ['sv paused', null, 'saving paused']);
	// the colours: grey by default, amber for a real fault, and grey again for anything of a test game, whatever its state
	const css = fs.readFileSync(new URL('../extension/panel.js', import.meta.url), 'utf8');
	const amber = css.indexOf('.foot .sv.paused, .foot .sv.stuck, .foot .sv.failed { color: #d9a45a; }');
	const grey = css.indexOf('.foot .sv[data-kind=other] { color: #6f7a88;');
	// (its longer words take a line of their own above the switches: a real game's foot is laid out as before)
	assert.match(css, /\.foot \.sv\[data-kind=other\] \{ color: #6f7a88; flex-basis: 100%; order: -1; \} \.foot:has\(\.sv\[data-kind=other\]\) \{ flex-wrap: wrap;/);
	assert.ok(amber > 0 && grey > amber, 'the test games\' grey comes after (and so over) the amber of a fault');
	assert.doesNotMatch(css.slice(amber, amber + 80), /notsaved/);
});
