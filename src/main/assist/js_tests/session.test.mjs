// The battle session on a fake reader (no box, no browser). Run by `extension_test.py`; by hand: node --test js_tests/
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import zlib from 'node:zlib';
import { BattleSession, endedText, ReaderRefused, Unreachable, keyword } from '../extension/session.js';
import { matchTeam, pack, parsePacked } from '../extension/team.js';

const here = (p) => new URL(p, import.meta.url);
const tables = JSON.parse(fs.readFileSync(here('../extension/tables.json')));
const rec = JSON.parse(zlib.gunzipSync(fs.readFileSync(here('../testdata/battle.json.gz'))));
const skip = new Set(tables.room_skip);
const isReq = (ln) => ln.startsWith('|request|');

/** A reader that opens a decision at every actionable request, and records what it was given. */
class FakeReader {
	constructor(world, q, ops) {
		Object.assign(this, { world, n: 0, ops: [] });
		world.opened.push(q);
		let frame = null;
		let at = null;
		ops.forEach((op, i) => {
			const f = this.take(op);
			if (f) [frame, at] = [f, i];
		});
		this.replayed = { frame, at, label: null };
	}
	take(op) {
		this.ops.push(op);
		if (op.c !== undefined) return null;
		if (op.w.some((ln) => ln.includes('|zzz|'))) throw new ReaderRefused('unknown keyword zzz');
		const r = op.w.find(isReq);
		const q = r && JSON.parse(r.slice(9));
		if (!q || q.wait) return null;
		assert.equal(op.w.at(-1), r, 'a request must end its write');
		const moves = q.active ? q.active[0].moves.map((m, i) => [6 + i, `move ${m.id}`]) : [];
		const switches = q.side.pokemon.map((p, i) => [i, `switch ${p.ident.replace(/^p[12]: /, '')}`]).filter(([i]) => !q.side.pokemon[i].active && !q.side.pokemon[i].condition.endsWith(' fnt'));
		return JSON.stringify({ frame: { dtype: '<f4', shape: [1], b64: 'AAAAAA==' }, mask: Array(11).fill(1), tokens: Object.fromEntries([...switches, ...moves]), turn: 1, rqid: q.rqid, n: this.n++ });
	}
	async feed(w) {
		if (this.world.down) throw new Unreachable('down');
		return { frame: this.take({ w }) };
	}
	async choose(c) { this.take({ c }); }
	async label() { return { label: null }; }
	async close() { this.world.closed++; }
}

function make({ team = rec.team, room = rec.room, saved = null } = {}) {
	const world = { opened: [], closed: 0, down: false, reader: null };
	const s = new BattleSession({ room, tables, account: rec.name, teams: () => [].concat(team), saved,
		open: async (q, ops) => {
			if (world.down) throw new Unreachable('down');
			world.reader = new FakeReader(world, q, ops);
			return world.reader;
		} });
	return { s, world };
}
/** Play the recorded battle up to its k-th decision; answers with the recorded choices. Returns the server's log. */
async function playTo(s, k, from = 0, messages = rec.messages) {
	const log = [];
	let done = 0;
	for (let i = 0; i < messages.length && done < k; i++) {
		const lines = messages[i];
		if (i >= from) await s.onMessage(lines);
		for (const ln of lines) if (ln !== '' && !skip.has(keyword(ln)) && !isReq(ln) && keyword(ln) !== 'error') log.push(ln);
		if (rec.decisions[done]?.after === i + 1) {
			done++;
			if (done < k) s.onSent(`/choose ${rec.decisions[done - 1].token}|${s.rqid}`);
		}
	}
	return log;
}
const init = (log) => ['|init|battle', '|title|x', ...log];

test('room lines are dropped, one message is one write, every other line is fed', async () => {
	const { s, world } = make();
	await playTo(s, 3);
	const fed = world.reader.ops.filter((o) => o.w).map((o) => o.w);
	assert.ok(fed.flat().every((ln) => ln !== '' && !skip.has(keyword(ln))));
	const want = rec.messages.slice(0, rec.decisions[2].after).map((m) => m.filter((ln) => ln !== '' && !skip.has(keyword(ln)))).filter((m) => m.length);
	assert.deepEqual(fed.flat(), want.flat());
	assert.equal(s.decision.frame.rqid, JSON.parse(rec.decisions[2].raw).rqid);
});

test('a choice is noted on the reader before the next write, in the reader\'s own words', async () => {
	const { s, world } = make();
	await playTo(s, 1);
	s.onSent(`/choose move 1|${s.rqid}`);
	assert.equal(s.choice.token, `move ${s.request.active[0].moves[0].id}`);
	await s.onMessage(['|move|p1a: X|Y']);
	assert.deepEqual(world.reader.ops.at(-2), { c: `move ${s.request.active[0].moves[0].id}` });
	assert.equal(s.decision, null, 'old advice must not outlive the turn');
});

test('a choice for an older request is not this one\'s', async () => {
	const { s } = make();
	await playTo(s, 1);
	s.onSent(`/choose move 1|${s.rqid - 2}`);
	assert.equal(s.choice, null);
	s.onSent(`/choose move 1|${s.rqid}`);
	s.onSent('/undo');
	assert.equal(s.choice, null);
});

// The public site's page sends the request id as `<number>.<16 hex digits>`, new with every
// message, while the request says the bare number. The session compared the whole text with the number, so every
// choice was dropped ("your choice was not seen"). Our own servers send the bare number, so no local test showed it.
test('the real site\'s request id (a number, a dot, sixteen hex digits) names the request by its number', async () => {
	const { s, world } = make();
	await playTo(s, 1);
	const moves = s.request.active[0].moves;
	const bench = s.request.side.pokemon.findIndex((p) => !p.active);
	const name = s.request.side.pokemon[bench].ident.replace(/^p[12]: /, '');
	const R = s.rqid;
	const real = (n, hex = 'fedcba9876543210') => `${n}.${hex}`;
	for (const [sent, token] of [[`/choose move 2|${real(R)}`, `move ${moves[1].id}`], [`/move 2|${real(R, '0123456789abcdef')}`, `move ${moves[1].id}`],
		[`/choose switch ${bench + 1}|${real(R)}`, `switch ${name}`], [`/switch ${bench + 1}|${real(R, 'ffffffffffffffff')}`, `switch ${name}`]]) {
		s.choice = null;
		s.onSent(sent);
		assert.equal(s.choice?.token, token, sent);
		assert.equal(s.choice.rqid, R);
	}
	// taking it back in the same form; an undo for another request is not ours to act on
	for (const [undo, left] of [[`/undo |${real(R)}`, null], [`/undo |${real(R - 2)}`, `move ${moves[0].id}`]]) {
		s.onSent(`/choose move 1|${real(R)}`);
		s.onSent(undo);
		assert.equal(s.choice?.token ?? null, left, undo);
	}
	// a late click for the request before this one (the same number of digits, another number): not this decision's
	s.choice = null;
	s.onSent(`/choose move 2|${real(R - 2)}`);
	assert.equal(s.choice, null);
	s.onSent(`/choose move 1|${real(R)}`);
	s.onSent(`/choose move 2|${real(R - 2)}`);
	assert.equal(s.choice.token, `move ${moves[0].id}`, 'a late click does not replace the choice that stands');
	// a request id that cannot be read goes by the open request rather than being dropped
	s.choice = null;
	s.onSent('/choose move 2|not-a-number');
	assert.equal(s.choice?.token, `move ${moves[1].id}`);
	// ... and the choice reaches the reader and the "last turn" line, as a plain one does
	s.onSent(`/choose move 1|${real(R)}`);
	for (let i = rec.decisions[0].after; i < rec.decisions[1].after; i++) await s.onMessage(rec.messages[i]);
	assert.deepEqual(world.reader.ops.filter((op) => op.c !== undefined), [{ c: `move ${moves[0].id}` }]);
	assert.deepEqual(s.lastChoice(), { id: `${rec.room}#0`, token: `move ${moves[0].id}`, text: 'move 1', inferred: false });
});

test('a choice the server refuses does not stand; a refused undo leaves the choice standing', async () => {
	const { s } = make();
	await playTo(s, 1);
	const moves = s.request.active[0].moves;
	const R = s.rqid;
	// a switch out of a trap: `[Unavailable choice]` (the server then sends the request again, corrected)
	s.onSent(`/choose switch 2|${R}`);
	assert.ok(s.choice);
	await s.onMessage(['|error|[Unavailable choice] Can\'t switch: The active Pokémon is trapped']);
	assert.equal(s.choice, null, 'a refused choice is not "You have chosen for this turn"');
	assert.ok(s.decision && !s.dead, 'and the decision stays open');
	s.onSent(`/choose move 9|${R}`);
	await s.onMessage(['|error|[Invalid choice] Can\'t move: Your Pokémon doesn\'t have a move matching 9']);
	assert.equal(s.choice, null);
	// an undo the server refuses: what was chosen still stands
	s.onSent(`/choose move 1|${R}`);
	s.onSent(`/undo |${R}`);
	assert.equal(s.choice, null);
	await s.onMessage(['|error|[Invalid choice] Can\'t undo: A trapped/disabled Pokémon was revealed']);
	assert.equal(s.choice?.token, `move ${moves[0].id}`);
	// "too late" answers a click for a request that is gone: the choice for this one is untouched
	await s.onMessage(['|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started']);
	assert.equal(s.choice?.token, `move ${moves[0].id}`);
});

test('a switch the server refuses, after which it sends the request again: the turn before reads "refused", never "not seen"', async () => {
	const { s } = make();
	await playTo(s, 1);
	const bench = s.request.side.pokemon.findIndex((p) => !p.active);
	const name = s.request.side.pokemon[bench].ident.replace(/^p[12]: /, '');
	const first = s.decision.id;
	s.onSent(`/choose switch ${bench + 1}|${s.rqid}.fedcba9876543210`);
	// the refusal, and the same request again with the trap said outright (a new request id, as the server gives it)
	const again = JSON.parse(s.requestText);
	again.rqid += 2;
	again.active[0].trapped = true;
	await s.onMessage(['|error|[Unavailable choice] Can\'t switch: The active Pokémon is trapped', `|request|${JSON.stringify(again)}`]);
	assert.ok(s.decision && s.decision.id !== first, 'the corrected request is a decision of its own');
	assert.equal(s.choice, null);
	assert.deepEqual(s.lastChoice(), { id: first, token: `switch ${name}`, text: `switch ${bench + 1}`, inferred: false, refused: true });
	// a choice that then stands is the new decision's, and a refusal that was followed by another choice is forgotten
	s.onSent(`/choose move 1|${s.rqid}`);
	assert.equal(s.choice.token, `move ${s.request.active[0].moves[0].id}`);
	assert.equal(s.turnedDown, null);
});

test('every way a client words a choice names the same thing, the newer client\'s way of taking one back included', async () => {
	const { s } = make();
	await playTo(s, 1);
	const moves = s.request.active[0].moves;
	const bench = s.request.side.pokemon.findIndex((p) => !p.active);
	const name = s.request.side.pokemon[bench].ident.replace(/^p[12]: /, '');
	const R = s.rqid;
	for (const [sent, token] of [
		[`/choose move 2|${R}`, `move ${moves[1].id}`], ['/choose move 2', `move ${moves[1].id}`], ['/move 2', `move ${moves[1].id}`], [`/move 2|${R}`, `move ${moves[1].id}`],
		[`/choose move ${moves[1].id}|${R}`, `move ${moves[1].id}`], [`/move ${moves[1].move}`, `move ${moves[1].id}`], [`/choose move ${moves[1].move}|${R}`, `move ${moves[1].id}`],
		[`/choose switch ${bench + 1}|${R}`, `switch ${name}`], [`/switch ${bench + 1}`, `switch ${name}`], [`/switch ${name}`, `switch ${name}`], [`/choose switch ${name.toLowerCase()}|${R}`, `switch ${name}`],
	]) {
		s.choice = null;
		s.onSent(sent);
		assert.equal(s.choice?.token, token, sent);
	}
	// taking it back: the older client's `/undo`, the newer one's `/undo |<request id>`; one for another request is not ours to act on
	for (const [undo, left] of [['/undo', null], [`/undo |${R}`, null], [`/undo |${R - 2}`, `move ${moves[0].id}`]]) {
		s.onSent(`/choose move 1|${R}`);
		s.onSent(undo);
		assert.equal(s.choice?.token ?? null, left, undo);
	}
	// a change of mind: the later one stands; one that names nothing legal is kept as sent, with no token
	s.onSent(`/choose move 1|${R}`);
	s.onSent(`/choose switch ${bench + 1}|${R}`);
	assert.equal(s.choice.token, `switch ${name}`);
	s.onSent(`/choose move 9|${R}`);
	assert.deepEqual([s.choice.token, s.choice.text], [null, 'move 9']);
});

test('a choice sent before its frame is here is kept, and named when the frame comes', async () => {
	// (before 1.2.2, with no decision open the choice was dropped, and the next turn said "not seen")
	// 1. the add-on restarted in the middle of a battle (an update, then the page's reload): the reader is rebuilt a moment later
	const first = make();
	const log = await playTo(first.s, 3);
	const saved = structuredClone(first.s.save());
	for (const how of ['clicked before the reader was back', 'chosen before the reload: the server says so again']) {
		const { s, world } = make({ saved: structuredClone(saved) });
		assert.equal(s.decision, null);
		if (how.startsWith('clicked')) s.onSent(`/choose move 1|${s.rqid}`);
		else {
			await s.onMessage(init(log));
			await s.onMessage([`|request|${s.requestText}`, '|sentchoice|move 1']);
		}
		assert.deepEqual([s.choice?.token, s.choice?.text], [null, 'move 1'], how);
		assert.equal(await s.retry(), true);
		const token = `move ${s.request.active[0].moves[0].id}`;
		assert.equal(s.choice.token, token, how);
		const id = s.decision.id;
		await s.onMessage(['|move|p1a: X|Y']);
		assert.deepEqual(world.reader.ops.at(-2), { c: token }, 'and the reader is told before the next write');
		assert.deepEqual(s.lastChoice(), { id, token, text: 'move 1', inferred: false });
	}
	// 2. the box did not answer when the request came
	const { s, world } = make();
	await playTo(s, 2);
	s.onSent(`/choose ${rec.decisions[1].token}|${s.rqid}`);
	world.down = true;
	for (let i = rec.decisions[1].after; i < rec.decisions[2].after; i++) await s.onMessage(rec.messages[i]);
	assert.ok(s.lost && !s.decision);
	s.onSent(`/choose move 1|${s.rqid}`);
	assert.deepEqual([s.choice.token, s.choice.text], [null, 'move 1']);
	world.down = false;
	assert.equal(await s.retry(), true);
	assert.equal(s.choice.token, `move ${s.request.active[0].moves[0].id}`);
	// a choice that says no request id, with no decision open, cannot be placed, and is not guessed at
	const lone = make({ saved: structuredClone(saved) }).s;
	lone.onSent('/move 1');
	assert.equal(lone.choice, null);
});

test('a choice the page never sent is read from the battle, marked, and never passed off as a click', async () => {
	const turn = async (lines) => {
		const { s } = make();
		await playTo(s, 1);
		const id = s.decision.id;
		const q = s.request;
		await s.onMessage(typeof lines === 'function' ? lines(q) : lines);
		return { last: s.lastChoice(), id, q };
	};
	const name = (q) => q.side.pokemon.find((p) => !p.active).ident.replace(/^p[12]: /, '');
	// our move, whoever went first
	let r = await turn((q) => ['|', '|move|p2a: Foe|Tackle|p1a: X', '|-damage|p1a: X|90/100', `|move|p1a: X|${q.active[0].moves[2].move}|p2a: Foe`, '|turn|2']);
	assert.deepEqual(r.last, { id: r.id, token: `move ${r.q.active[0].moves[2].id}`, text: null, inferred: true });
	// our switch
	r = await turn((q) => ['|', `|switch|p1a: ${name(q)}|Whatever, M|100/100`, '|move|p2a: Foe|Tackle|p1a: X', '|turn|2']);
	assert.deepEqual(r.last, { id: r.id, token: `switch ${name(r.q)}`, text: null, inferred: true });
	// it could not move, fainted first, or was dragged out: the battle does not say what was chosen, and nothing is made up
	for (const lines of [['|', '|cant|p1a: X|slp', '|turn|2'], ['|', '|move|p2a: Foe|Tackle|p1a: X', '|faint|p1a: X'], ['|', '|move|p2a: Foe|Roar|p1a: X', '|drag|p1a: Z|Whatever|100/100', '|turn|2']]) {
		r = await turn(lines);
		assert.deepEqual(r.last, { id: r.id, token: null, text: null, inferred: false }, lines[1]);
	}
	// a choice that WAS seen is never overruled by what the battle shows (a move that called another, a miss, ...)
	const { s } = make();
	await playTo(s, 1);
	s.onSent(`/choose move 1|${s.rqid}`);
	const q = s.request;
	await s.onMessage(['|', `|move|p1a: X|${q.active[0].moves[3].move}|p2a: Foe`, '|turn|2']);
	assert.deepEqual([s.lastChoice().token, s.lastChoice().inferred], [`move ${q.active[0].moves[0].id}`, false]);
});

test('a line the reader refuses ends the advice and carries the evidence', async () => {
	const { s, world } = make();
	await playTo(s, 2);
	await s.onMessage(['|move|p1a: X|Y', '|zzz|']);
	assert.match(s.dead, /zzz/);
	assert.deepEqual(s.refused.offending, ['|move|p1a: X|Y', '|zzz|']);
	assert.ok(s.refused.stream.length > 5 && s.refused.recorded === false);
	assert.equal(world.closed, 1);
	const n = world.reader.ops.length;
	await s.onMessage(['|turn|9']);
	assert.equal(world.reader.ops.length, n, 'nothing is read after a refusal');
});

test('[Invalid choice]: autoplay\'s own choice halts, the player\'s own click does not', async () => {
	for (const auto of [true, false]) {
		const { s } = make();
		await playTo(s, 1);
		s.onSent(`/choose move 1|${s.rqid}`, auto);
		await s.onMessage(['|error|[Invalid choice] Can\'t move']);
		assert.equal(!!s.refused, auto);
		assert.equal(!!s.decision, !auto);
	}
});

test('no team seen, or another team: no advice', async () => {
	const other = pack(parsePacked(rec.team).map((m, i) => (i ? m : { ...m, evs: [0, 0, 0, 0, 0, 0], nature: 'serious' })));
	for (const team of [[], [other]]) {
		const { s, world } = make({ team });
		await playTo(s, 1);
		assert.match(s.dead, /did not see the team/);
		assert.equal(world.opened.length, 0);
	}
	const { s, world } = make({ team: [other, rec.team] });
	await playTo(s, 1);
	assert.ok(s.decision && world.opened.length === 1, 'an older team that matches is found');
});

test('another format, or a battle already under way: no advice', async () => {
	const a = make({ room: 'battle-gen9ou-1' });
	assert.match(a.s.dead, /gen3ou only/);
	const { s, world } = make();
	const log = await playTo(make().s, 3);
	await s.onMessage(init(log));
	assert.match(s.dead, /already under way/);
	assert.equal(world.opened.length, 0);
});

test('someone else\'s battle: watching, never advice', async () => {
	const { s, world } = make();
	const log = await playTo(make().s, 1);
	await s.onMessage(init(log), 'Someone Else');
	assert.equal(s.playing, false);
	await s.onMessage(rec.messages.find((m) => m.some(isReq)));
	assert.equal(world.opened.length, 0);
});

// The defect in 1.2.2: reloading the page on one's own finished battle said "You are watching this battle, not playing it".
test('a battle that had ended when it was first seen is over, whoever is asking: not watched, not read, not saved', async () => {
	const log = await playTo(make().s, 3);
	// (the page joins before it is logged in: the two players' names are not the account's)
	for (const [account, end, winner, says] of [['Guest 7', `|win|${rec.name}`, rec.name, `This battle is over. ${rec.name} won.`], [rec.name, '|win|Them', 'Them', 'This battle is over. Them won.'],
		['Guest 7', '|tie', null, 'This battle is over. It ended in a tie.']]) {
		const { s, world } = make();
		await s.onMessage(init([...log, '|', end, '|raw|ratings']), account);
		assert.deepEqual([s.ended, s.over, s.winner, s.dead], [true, true, winner, null]);
		assert.notEqual(s.playing, false, 'never "you are watching this battle"');
		assert.equal(endedText(s), says);
		assert.deepEqual([world.opened.length, s.ops.length, s.team, s.side], [0, 0, null, null], 'no reader is opened and there is nothing to store');
		await s.onMessage(rec.messages.find((m) => m.some(isReq)));
		assert.deepEqual([world.opened.length, s.decision], [0, null]);
	}
	// a battle that ends while it is being read keeps the words it had
	assert.equal(endedText({ over: false, winner: 'Me' }), 'Me won.');
	assert.equal(endedText({ over: false, winner: null }), 'The battle ended in a tie.');
	// and a battle that is really being watched and still runs is still "watching" (the test above)
	const { s } = make();
	await s.onMessage(init(log), 'Guest 7');
	assert.deepEqual([s.playing, s.ended, s.over], [false, false, false]);
});

test('a reload on our own turn reads nothing twice and keeps the decision', async () => {
	for (const asGuest of [false, true]) {
		const { s, world } = make();
		// a line only our own side is sent (Pressure on our lead): a page that is not logged in yet does not get it
		const messages = structuredClone(rec.messages);
		const m = messages.find((x) => x.includes('|turn|1'));
		m.splice(m.indexOf('|turn|1'), 0, '|-ability|p1a: X|Pressure|[silent]');
		const log = await playTo(s, 4, 0, messages);
		const before = world.reader.ops.length;
		const req = `|request|${s.requestText}`;
		const seen = asGuest ? log.filter((ln) => !ln.includes('|[silent]')).map((ln) => ln.replace(/(\d+)\/(\d+)/g, (_, a, b) => `${Math.ceil((100 * a) / b)}/100`)) : log;
		await s.onMessage(init([...seen, `|player|${s.side}|`]), asGuest ? 'Guest 7' : rec.name);
		await s.onMessage([`|player|${s.side}|`]);
		await s.onMessage([`|player|${s.side}|${rec.name}|1|`]);
		await s.onMessage([req, '|sentchoice|move 1']);
		assert.equal(s.dead, null);
		assert.equal(world.reader.ops.length, before);
		assert.ok(s.decision);
		assert.equal(s.choice.token, `move ${s.request.active[0].moves[0].id}`, 'a choice sent before the reload is remembered');
	}
});

// Seen in the browser proof on 2026-12-25 (twice, then explained by the panel's own hover text): after a reload the
// server's log held `|-curestatus|p2a: Blissey|brn|[from] ability: Natural Cure|[silent]` where the live stream had
// carried nothing, one line more than was read, and a sound battle was declared unreadable. A silent line is not sent
// to every viewer: the log of a join may hold one of the other side's.
test('a reload whose log holds a silent line of the other side that was never sent live is still the same battle', async () => {
	for (const asGuest of [false, true]) {
		const { s, world } = make();
		const log = await playTo(s, 4, 0);
		const before = world.reader.ops.length;
		const req = `|request|${s.requestText}`;
		const foe = s.side === 'p1' ? 'p2' : 'p1';
		const theirs = `|-curestatus|${foe}a: Blissey|brn|[from] ability: Natural Cure|[silent]`;
		const seen = (asGuest ? log.filter((ln) => !ln.includes('|[silent]')).map((ln) => ln.replace(/(\d+)\/(\d+)/g, (_, a, b) => `${Math.ceil((100 * a) / b)}/100`)) : [...log]);
		// (in the middle of what was read, as it was seen: before a switch of theirs)
		seen.splice(seen.findIndex((ln) => ln.startsWith('|turn|2')), 0, theirs);
		assert.equal(seen.length, (asGuest ? log.filter((ln) => !ln.includes('|[silent]')).length : log.length) + 1);
		await s.onMessage(init([...seen, `|player|${s.side}|`]), asGuest ? 'Guest 7' : rec.name);
		await s.onMessage([`|player|${s.side}|`]);
		await s.onMessage([`|player|${s.side}|${rec.name}|1|`]);
		await s.onMessage([req]);
		assert.equal(s.dead, null, `as ${asGuest ? 'a guest' : 'the player'}: ${s.dead} ${s.deadDetail || ''}`);
		assert.equal(world.reader.ops.length, before, 'nothing is read twice, and the line that was never sent live is not fed');
		assert.ok(s.decision);
	}
	// a line that differs and is NOT silent still makes the battle unreadable, and says which line
	const { s } = make();
	const log = await playTo(s, 4, 0);
	const wrong = [...log];
	const at = wrong.findIndex((ln) => ln.startsWith('|turn|2'));
	wrong.splice(at, 0, '|-curestatus|p2a: Blissey|brn|[from] ability: Natural Cure');
	await s.onMessage(init([...wrong, `|player|${s.side}|`]), rec.name);
	assert.match(s.dead, /did not match what was read before/);
	assert.match(s.deadDetail, /Sent now: \|-curestatus\|p2a: Blissey\|brn\|\[from\] ability: Natural Cure/);
});

test('a reload across exactly one round is caught up; across two it is not', async () => {
	const k = 4;
	const later = (n) => {
		const upTo = rec.decisions[k + n - 1].after;
		return rec.messages.slice(rec.decisions[k - 1].after, upTo);
	};
	const { s } = make();
	const log = await playTo(s, k);
	const missed = later(1).flat().filter((ln) => ln !== '' && !skip.has(keyword(ln)) && !isReq(ln) && keyword(ln) !== 'error');
	const req = JSON.parse(later(1).at(-1).find(isReq).slice(9));
	const at = (rqid) => [`|request|${JSON.stringify({ ...req, rqid })}`];
	await s.onMessage(init([...log, ...missed]));
	await s.onMessage(at(s.rqid + 2));
	assert.equal(s.dead, null);
	assert.equal(s.decision.frame.n, k);
	const t = make().s;
	await playTo(t, k);
	await t.onMessage(init([...log, ...missed]));
	await t.onMessage(at(t.rqid + 4));
	assert.match(t.dead, /more than one choice/);
	const g = make().s;
	await playTo(g, k);
	await g.onMessage(init([...log, `|-damage|${g.side}a: X|50/100`]), 'Guest 7');
	assert.match(g.dead, /spectator/, 'our own HP rounded is not what a player is sent');
	const d = make().s;
	await playTo(d, k);
	await d.onMessage(init([...log.slice(0, -1), '|turn|99']));
	assert.match(d.dead, /did not match/);
});

test('a lost reader is rebuilt from everything it had read, the choice included', async () => {
	const { s, world } = make();
	await playTo(s, 3);
	world.down = true;
	s.onSent(`/choose move 1|${s.rqid}`);
	await s.onMessage(rec.messages[rec.decisions[2].after]);
	assert.ok(s.lost && !s.dead && !s.decision);
	assert.equal(await s.retry(), false);
	const ops = structuredClone(s.ops);
	world.down = false;
	assert.equal(await s.retry(), true);
	assert.deepEqual(world.reader.ops, ops);
	const again = make({ saved: JSON.parse(JSON.stringify(s.save())) });
	assert.equal(await again.s.retry(), true, 'and from what was saved, after a restart');
	assert.deepEqual(again.world.reader.ops, ops);
});

test('a team is matched on stats and moves, with the server\'s Hidden Power IVs', () => {
	const req = JSON.parse(rec.messages.flat().find(isReq).slice(9));
	assert.ok(matchTeam(tables, rec.team, req));
	const moved = structuredClone(req);
	moved.side.pokemon[2].stats.spe += 1;
	assert.equal(matchTeam(tables, rec.team, moved), null);
	const packed = 'Zapdos|||pressure|thunderbolt,hiddenpowerice|Modest|0,0,0,252,0,252|||||,,,,,';
	const mon = () => ({ side: { pokemon: [{ details: 'Zapdos', condition: '321/321', moves: ['thunderbolt', 'hiddenpowerice70'],
		stats: { atk: 0, def: 0, spa: 383, spd: 216, spe: 299 } }] } });
	const st = mon().side.pokemon[0].stats;
	// Modest Zapdos, IVs 30 / 30 in Attack and Defence (Hidden Power Ice)
	st.atk = Math.floor(((Math.floor((2 * 90 + 30) * 100 / 100) + 5) * 90) / 100);
	st.def = Math.floor((2 * 85 + 30) * 100 / 100) + 5;
	const got = matchTeam(tables, packed, { side: { pokemon: [{ ...mon().side.pokemon[0], stats: st }] } });
	assert.ok(got && got.includes('|31,30,30,31,31,31|'), String(got));
});

test('our own forfeit with the room closed: the battle is over though the server\'s result never came, and it says how', async () => {
	const { s, world } = make();
	await playTo(s, 1);
	assert.equal(s.forfeited(), true);
	assert.deepEqual([s.ended, s.decision, s.endHow], [true, null, { how: 'forfeit', by: 'us', said: false }]);
	assert.equal(endedText(s), 'You forfeited this battle.');
	assert.equal(s.forfeited(), false, 'once');
	// the server's own words, when they do come, are the ones kept
	const t = make().s;
	await playTo(t, 1);
	await t.onMessage(['|', `|-message|${rec.name} forfeited.`, '|', '|win|Someone']);
	assert.deepEqual([t.ended, t.endHow, t.forfeited()], [true, { how: 'forfeit', by: 'us' }, false]);
	assert.equal(endedText(t), 'Someone won.');
	const u = make().s;
	await playTo(u, 1);
	await u.onMessage(['|', '|-message|Someone lost due to inactivity.', '|', `|win|${rec.name}`]);
	assert.deepEqual(u.endHow, { how: 'inactivity', by: 'them' });
	assert.ok(world);
});
