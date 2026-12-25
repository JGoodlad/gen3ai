// The battle session on a fake reader (no box, no browser). Run by `extension_test.py`; by hand: node --test js_tests/
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import zlib from 'node:zlib';
import { BattleSession, ReaderRefused, Unreachable, keyword } from '../extension/session.js';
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
		return JSON.stringify({ frame: { dtype: '<f4', shape: [1], b64: 'AAAAAA==' }, mask: Array(11).fill(1), tokens: Object.fromEntries(moves), turn: 1, rqid: q.rqid, n: this.n++ });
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
