// The one file that moves Showdown's own battle picture (`extension/picture.js`), on stand-ins for the two public
// clients' battle rooms (their own names: `app.rooms[id]` with `battleEnded` and `pause()`; `PS.rooms[id]`; a battle
// with `stepQueue`, `currentStep`, `turn`, `paused`, `seeking`, `seekTurn`, `pause`). What must hold: only a FINISHED
// battle is ever touched, looked at again before and after every step; it is paused before it is moved; a seek is
// waited for; the answer is "ok" only when the picture is paused at exactly that turn's first line; and the file can
// send, receive, press and create nothing.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const SRC = fs.readFileSync(new URL('../extension/picture.js', import.meta.url), 'utf8');
const LINES = ['|player|p1|a', '|start', '|switch|p1a: A|A|100/100', '|turn|1', '|move|p1a: A|Surf|p2a: B', '|turn|2', '|move|p1a: A|Surf|p2a: B', '|faint|p2a: B', '|switch|p2a: C|C|100/100', '|turn|3',
	'|move|p1a: A|Surf|p2a: C', '|faint|p2a: C', '|win|a'];

/** A battle as the clients' own `Battle`: a seek takes `lag` looks to finish; unpaused, it plays on after it. */
function battle({ lines = LINES, lag = 0, plays = true } = {}) {
	const b = { stepQueue: [...lines], currentStep: lines.length, turn: 3, paused: false, seeking: null, atQueueEnd: true, calls: [],
		pause() { b.calls.push('pause'); b.paused = true; },
		seekTurn(n) {
			b.calls.push(`seekTurn ${n}`);
			b.seeking = n;
			b.left = lag;
			if (!lag) b.land();
		},
		land() {
			b.currentStep = b.stepQueue.indexOf(`|turn|${b.seeking}`) + 1;
			b.turn = b.seeking;
			b.seeking = null;
			b.atQueueEnd = false;
			if (!b.paused && plays) b.currentStep++;          // (unpaused, the client plays on from the turn at once)
		} };
	return b;
}
function page({ client = 'older', b = battle(), room = {} } = {}) {
	let fns = null;
	const rooms = { 'battle-gen3ou-1': client === 'older' ? { battle: b, battleEnded: true, request: null, pause() { b.calls.push('room.pause'); this.battlePaused = true; b.pause(); }, ...room } : { battle: b, request: null, ...room } };
	const w = { [client === 'older' ? 'app' : 'PS']: { rooms }, __gen3aiPictureTest: (f) => { fns = f; }, addEventListener() {}, document: { querySelector: () => null }, setTimeout };
	w.globalThis = w;
	vm.runInNewContext(SRC, w);
	// (a seek that is under way moves on by one look each time the file waits)
	const sleep = async () => { if (b.seeking !== null && --b.left <= 0) b.land(); };
	return { w, b, room: rooms['battle-gen3ou-1'], ...fns, sleep };
}
const ID = 'battle-gen3ou-1';
const plain = (x) => JSON.parse(JSON.stringify(x));

test('a finished battle is paused, then put at the start of the turn, and the answer says so', async () => {
	for (const client of ['older', 'newer']) {
		const p = page({ client });
		assert.deepEqual(plain(await p.goTo(p.w, ID, 2, p.sleep)), { ok: true, turn: 2, paused: true }, client);
		// paused FIRST; the older client through its room's own pause, which sets the flag that survives hiding the room
		assert.deepEqual(p.b.calls, client === 'older' ? ['room.pause', 'pause', 'seekTurn 2'] : ['pause', 'seekTurn 2'], client);
		assert.equal(p.b.stepQueue[p.b.currentStep - 1], '|turn|2');
		if (client === 'older') assert.equal(p.room.battlePaused, true);
		assert.deepEqual(plain(p.where(p.w, ID)), { ok: true, turn: 2, atStart: true, paused: true, atEnd: false, moving: false, last: 3 });
	}
});

test('a battle that is not finished is never touched: no pause, no seek', async () => {
	const running = LINES.slice(0, -1);
	for (const [name, o, why] of [
		['its lines hold no result', { b: battle({ lines: running }) }, 'the battle is not over'],
		['the older client does not say it ended', { room: { battleEnded: false } }, 'the client does not say this battle ended'],
		['the older client does not say it ended, and holds a request', { room: { battleEnded: false, request: { rqid: 4 } } }, 'the client does not say this battle ended'],
		['the older client says nothing about the end at all', { room: { battleEnded: undefined } }, 'the client does not say this battle ended'],
		['the newer client, a request open', { client: 'newer', room: { request: { rqid: 4 } } }, 'the battle still asks for a choice'],
		['the newer client, no result', { client: 'newer', b: battle({ lines: running }) }, 'the battle is not over']]) {
		const p = page(o);
		assert.deepEqual(plain(await p.goTo(p.w, ID, 2, p.sleep)), { ok: false, why }, name);
		assert.deepEqual(p.b.calls, [], name);
		assert.deepEqual(plain(p.where(p.w, ID)), { ok: false, why }, name);
	}
});

// Measured in a real client (the bench's look-back scene, a game played to its end): the older client's room keeps the
// LAST request of a finished game for good (`request: {rqid: 22, requestType: 'move'}` beside `battleEnded: true`;
// only its own "First turn" takes it away), while the newer client takes its request away when the result comes.
// Read as "a choice is still asked", that object kept every finished game of the older client from being moved.
test('the older client keeps the last request of a finished game: its own word that the battle ended is what counts', async () => {
	const p = page({ room: { battleEnded: true, request: { rqid: 22, requestType: 'move' } } });
	assert.equal(p.notFinished(p.find(p.w, ID)), null);
	assert.deepEqual(plain(await p.goTo(p.w, ID, 2, p.sleep)), { ok: true, turn: 2, paused: true });
	assert.deepEqual(p.b.calls, ['room.pause', 'pause', 'seekTurn 2']);
	// the newer client has no such flag: there a request that is held is open, and the battle is left alone
	const newer = page({ client: 'newer', room: { battleEnded: true, request: { rqid: 22, requestType: 'move' } } });
	assert.deepEqual(plain(await newer.goTo(newer.w, ID, 2, newer.sleep)), { ok: false, why: 'the battle still asks for a choice' });
	assert.deepEqual(newer.b.calls, []);
});

test('a room, a turn or a client it does not know: "not available here", and nothing is called', async () => {
	const p = page();
	for (const id of ['battle-gen3ou-2', 'lobby', '', null, 'battle-gen3ou-1; x', '__proto__']) assert.deepEqual(plain(await p.goTo(p.w, id, 2, p.sleep)), { ok: false, why: 'not available here' }, String(id));
	for (const turn of [0, 4, -1, 2.5, '2', null, Infinity]) assert.deepEqual(plain(await p.goTo(p.w, ID, turn, p.sleep)), { ok: false, why: 'no such turn in this battle' }, String(turn));
	assert.deepEqual(p.b.calls, []);
	// a client whose battle is not shaped as the public clients' are
	const odd = page({ b: { stepQueue: 'x', seekTurn() {}, pause() {} } });
	assert.deepEqual(plain(await odd.goTo(odd.w, ID, 2, odd.sleep)), { ok: false, why: 'not available here' });
	const noPause = page({ room: { pause: undefined } });
	assert.deepEqual(plain(await noPause.goTo(noPause.w, ID, 2, noPause.sleep)), { ok: false, why: 'not available here' });
	assert.deepEqual(noPause.b.calls, []);
});

test('a seek that goes on after the call returns is waited for; one that never ends is reported, not claimed', async () => {
	const slow = page({ b: battle({ lag: 5 }) });
	assert.deepEqual(plain(await slow.goTo(slow.w, ID, 3, slow.sleep)), { ok: true, turn: 3, paused: true });
	const stuck = page({ b: battle({ lag: 1e9 }) });
	const r = plain(await stuck.goTo(stuck.w, ID, 2, stuck.sleep));
	assert.equal(r.ok, false);
	assert.equal(r.why, 'the picture did not reach the turn in time');
});

test('the answer is "ok" only when the picture is paused at exactly that turn\'s first line', async () => {
	// a client whose pause does not hold (the picture plays on past the turn's first line)
	const b = battle();
	b.pause = () => { b.calls.push('pause'); };
	const p = page({ client: 'newer', b });
	const r = plain(await p.goTo(p.w, ID, 2, p.sleep));
	assert.deepEqual(r, { ok: false, why: 'the picture is not at the start of that turn', turn: 2, paused: false });
	// the battle of the room was replaced while the seek ran, or began to ask for a choice
	const swapped = page({ b: battle({ lag: 2 }) });
	const going = swapped.goTo(swapped.w, ID, 2, async () => { swapped.room.battle = battle(); });
	assert.deepEqual(plain(await going), { ok: false, why: 'the battle changed meanwhile' });
	const asked = page({ client: 'newer', b: battle({ lag: 2 }) });
	assert.deepEqual(plain(await asked.goTo(asked.w, ID, 2, async () => { asked.room.request = { rqid: 9 }; asked.b.land(); })), { ok: false, why: 'the battle still asks for a choice' });
});

test('the file can send, receive, press and create nothing', () => {
	for (const word of ['.send(', 'receive(', '.click(', 'dispatchEvent', 'fetch(', 'WebSocket', 'createElement', 'innerHTML', '.run(', 'setQueue', '.reset(', '.play(', 'XMLHttpRequest', 'localStorage']) {
		assert.ok(!SRC.includes(word), `picture.js holds "${word}"`);
	}
	// what it calls of the client's: its own pause (the room's in the older client) and its own "go to turn"
	assert.deepEqual([...SRC.matchAll(/\b(?:r\.room|r\.battle|battle)\.(\w+)\(/g)].map((m) => m[1]).filter((f) => !['some', 'reduce'].includes(f)).sort(), ['pause', 'pause', 'seekTurn']);
});
