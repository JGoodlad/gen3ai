// THE LOOK-BACK after a game: its compact copy (made by the saver from the events it emits, and equal to the shared
// fixture the box's `saved_games.lookback` is held to), what a step is, every sentence about a choice, the first page,
// the notes, and the panel in that mode on a stand-in for the page: drawn from the saved data alone, closing by itself
// when a battle starts, and saying in words where Showdown's own picture is.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import '../extension/lookback.js';
import { ASK, eventsOf, FIXTURE, play, saverOver } from './lookback_game.mjs';

const LB = globalThis.Gen3Lookback;
const fixture = JSON.parse(fs.readFileSync(FIXTURE, 'utf8'));
const plain = (x) => JSON.parse(JSON.stringify(x));
const fresh = () => structuredClone(fixture.lookback);

// ---------------------------------------------------------------------------------------------- the copy
test('the look-back copy of a recorded game: the saver keeps it at the game\'s end, equal to the shared fixture', async () => {
	const g = await play({ after: false });
	const events = eventsOf(g.pieces);
	// the fixture's game without what followed its end: the same events, and the same copy
	const until = fixture.events.findIndex((e) => e.k === 'end');
	assert.deepEqual(events, fixture.events.slice(0, until + 1), 'testdata/lookback_fixture.json is what lookback_game.mjs records (node lookback_game.mjs --write)');
	const kept = g.store.m.get(`look:${g.id}`);
	assert.deepEqual(kept.copy, LB.copy(events, g.id), 'what the browser keeps is the copy of the events it sent');
	assert.equal(g.store.m.has(`lookopen:${g.id}`), false, 'what waited for the end is gone');
	// what follows the end (a mark, notes) is added to the kept copy, from a new saver over the same store
	const all = await play();
	assert.deepEqual(all.said, [true, true, true, true, true]);
	assert.deepEqual(eventsOf(all.pieces), fixture.events);
	assert.deepEqual(all.store.m.get(`look:${all.id}`).copy, fixture.lookback, 'the kept copy, with what followed the end, is the fixture\'s');
	assert.deepEqual(LB.copy(fixture.events, fixture.game), fixture.lookback);
	// (the browser keeps only what the copy needs of each event while the game runs: the answer is the same)
	assert.deepEqual(LB.copy(fixture.events.map(LB.reduce).filter(Boolean), fixture.game), fixture.lookback);
	// never the network's raw arrays, the reader's row, a request or what the page sent; and the lines of a reload are not there twice
	const text = JSON.stringify(fixture.lookback);
	assert.ok(JSON.stringify(fixture.events).includes('"b64"') && JSON.stringify(fixture.events).includes('|request|'));
	assert.doesNotMatch(text, /"b64"|"frame"|win_prob|\|request\|/);
	assert.doesNotMatch(text, /Them|battle-gen3ou/, 'the other player\'s name and the room are not in it');
	assert.equal(fixture.lookback.steps.flatMap((s) => s.lines).filter((ln) => ln === '|init|battle').length, 0);
	// by hand: six choices, the replacement inside turn 2 among them; each from the LAST shown of its request
	const c = fixture.lookback;
	assert.deepEqual(c.steps.map((s) => [s.rqid, s.turn]), [[2, 1], [4, 2], [5, 2], [7, 3], [9, 4], [11, 5]]);
	assert.deepEqual(c.head, { where: 'public', side: 'p1', rated: false, addon: '1.4.0', model: { id: 'm', name: 'M', sha256: 'f'.repeat(64) } });
	assert.deepEqual([c.end.result, c.end.how, c.end.by, c.end.turns], ['loss', 'forfeit', 'us', 5]);
	assert.deepEqual(c.steps[0].shown.pick[0], { token: 'move surf', label: 'Surf', p: 0.5, kind: 'move', id: 'surf', nick: null }, 'the last shown of request 2 (the earlier one gave Surf 40%)');
	assert.equal(c.steps[0].shown.chosen, 'move 1');
	assert.deepEqual(c.steps[0].advice, { status: 'ok', why: null, win: 0.55, pick: 'move surf', net_pick: null, probs: { 'switch Zap': 0.5, 'move surf': 0.25, 'move icebeam': 0.25 } });
	assert.deepEqual(c.steps[3].advice, { status: 'unreachable', why: 'the box at http://box.example:9371 did not answer (timeout)', win: null, pick: null, net_pick: null, probs: null });
	assert.equal(c.steps[3].shown, null);
	assert.deepEqual(c.steps[1].lines, ['|', '|move|p1a: Pert|Ice Beam|p2a: Skarmory', '|-supereffective|p2a: Skarmory', '|-damage|p2a: Skarmory|20/100', '|move|p2a: Skarmory|Drill Peck|p1a: Pert', '|-crit|p1a: Pert',
		'|-damage|p1a: Pert|0 fnt', '|faint|p1a: Pert'], 'the battle\'s lines from that request to the next');
	assert.deepEqual(c.marks.map((m) => [m.on, m.set]), [['game', true]]);
	assert.deepEqual(c.steps.map((s) => s.notes.length), [0, 2, 0, 0, 2, 0]);
});

// The copies are kept PER PLACE: a demo or a local game never pushes out the copy of a game on the real site (as with
// "last game"), and the copies of one place are held to a total size as well as to five.
test('the five copies are five of each place, and no more of a place than fit its allowance; the newest is always kept', async () => {
	let now = 1000;
	const first = await play({ after: false, room: 'battle-gen3ou-1', key: 'k1', now: () => now });
	const more = async (i, where) => {
		now = i * 1000;
		await play({ after: false, room: `battle-gen3ou-${i}`, key: `k${i}`, store: first.store, pieces: first.pieces, now: () => now, where });
	};
	for (let i = 2; i <= 5; i++) await more(i, 'public');
	for (let i = 6; i <= 12; i++) await more(i, 'demo');
	const m = first.store.m;
	const where = (id) => m.get(`done:${id}`).where;
	const looks = () => [...m.keys()].filter((k) => k.startsWith('look:')).map((k) => k.slice(5));
	assert.equal(looks().filter((id) => where(id) === 'public').length, 5, 'seven demo games later, all five public copies are still here');
	assert.equal(looks().filter((id) => where(id) === 'demo').length, 5, 'and the last five of the demo\'s');
	// one more public game: the oldest PUBLIC copy goes, no demo one
	await more(13, 'public');
	assert.equal(looks().filter((id) => where(id) === 'public').length, 5);
	assert.equal(looks().filter((id) => where(id) === 'demo').length, 5);
	const oldest = [...m.keys()].filter((k) => k.startsWith('done:') && m.get(k).where === 'public').sort((a, b) => m.get(a).endedAt - m.get(b).endedAt)[0].slice(5);
	assert.ok(!looks().includes(oldest), 'the public game that ended first has no copy any more');
	// the size: copies of one place that together pass its allowance go, oldest first; the newest stays whatever its size
	assert.ok(looks().every((id) => m.get(`look:${id}`).bytes > 1000), 'each copy says its size');
	const pub = looks().filter((id) => where(id) === 'public').sort((a, b) => m.get(`done:${b}`).endedAt - m.get(`done:${a}`).endedAt);
	for (const id of pub) m.set(`look:${id}`, { ...m.get(`look:${id}`), bytes: 5 << 20 });        // (as if each were a long game: 5 MB)
	const pieces = [...m.keys()].filter((k) => k.startsWith('piece:')).length;
	await more(14, 'public');
	const kept = looks().filter((id) => where(id) === 'public').sort((a, b) => m.get(`done:${b}`).endedAt - m.get(`done:${a}`).endedAt);
	assert.equal(kept.length, 3, 'the new one and the two 5 MB ones that fit 12 MB with it');
	assert.deepEqual(kept.slice(1), pub.slice(0, 2));
	assert.equal(looks().filter((id) => where(id) === 'demo').length, 5, 'the demo\'s are untouched by it');
	assert.equal([...m.keys()].filter((k) => k.startsWith('piece:')).length, pieces, 'and no piece of a game waiting for the box was touched');
});

test('only the last five finished games keep a copy; the settings page\'s button deletes them all', async () => {
	const { m } = await (async () => {
		let now = 1000;
		const first = await play({ after: false, room: 'battle-gen3ou-1', key: 'k1', now: () => now });
		for (let i = 2; i <= 7; i++) {
			now = i * 1000;
			await play({ after: false, room: `battle-gen3ou-${i}`, key: `k${i}`, store: first.store, pieces: first.pieces, now: () => now });
		}
		return first.store;
	})();
	const looks = [...m.keys()].filter((k) => k.startsWith('look:')).map((k) => k.slice(5));
	const done = [...m.keys()].filter((k) => k.startsWith('done:')).sort((a, b) => m.get(b).endedAt - m.get(a).endedAt).map((k) => k.slice(5));
	assert.equal(done.length, 7);
	assert.deepEqual(looks.sort(), done.slice(0, 5).sort(), 'the five that ended last');
	const store = { m, get: async (k) => structuredClone(m.get(k)), put: async (k, v) => void m.set(k, structuredClone(v)), del: async (k) => void m.delete(k), keys: async () => [...m.keys()] };
	const saver = saverOver(store, []);
	await saver.ready;
	assert.equal((await saver.look(done[0])).game, done[0]);
	assert.equal(await saver.look(done[6]), null, 'an older game has none here: the box is asked');
	await saver.forget();
	assert.deepEqual([...m.keys()].filter((k) => k.startsWith('look')), []);
});

// ---------------------------------------------------------------------------------------------- steps and words
test('a step is one CHOICE, not one turn; its label says both', () => {
	const st = LB.steps(fixture.lookback);
	assert.deepEqual(st.map((s) => s.label), ['Turn 1 (choice 1 of 6)', 'Turn 2 (choice 2 of 6)', 'Turn 2 (choice 3 of 6)', 'Turn 3 (choice 4 of 6)', 'Turn 4 (choice 5 of 6)', 'Turn 5 (choice 6 of 6)']);
	// the replacement after the faint is a choice of its own, INSIDE turn 2, after our Pert fainted
	assert.deepEqual(st.map((s) => [s.first, s.inside, s.after]), [[true, false, null], [true, false, null], [false, true, 'Pert'], [true, false, null], [true, false, null], [true, false, null]]);
	// a choice the server refused and asked again is a second choice of its turn with nothing in between: not inside it
	const c = fresh();
	c.steps[3].lines = ['|error|[Invalid choice] Can\'t switch: The active Pokémon is trapped'];
	c.steps.splice(4, 0, { ...structuredClone(c.steps[3]), rqid: 8 });
	assert.deepEqual(LB.steps(c).slice(3, 5).map((s) => [s.turn, s.first, s.inside]), [[3, true, false], [3, false, false]]);
	// Showdown's own controls put the picture at a turn: the first choice of that turn; before turn 1, the first page
	assert.deepEqual([0, 1, 2, 3, 4, 5, 9].map((t) => LB.follow(fixture.lookback, t)), [-1, 0, 1, 3, 4, 5, 5]);
});

test('"You chose", in every case, as the saved decision has it', () => {
	const c = fixture.lookback;
	const said = (i, copy = c) => LB.chose(copy, i);
	assert.deepEqual(said(0), { kind: 'agreed', said: ['You chose Surf', 'our pick too'] });
	assert.deepEqual(said(1), { kind: 'differed', said: ['You chose Ice Beam', 'our pick was Surf (50%)'] });
	// a choice made by a mark under Showdown's buttons says the mark; a word this add-on does not know is not said
	const marked = fresh();
	marked.steps[0].decision.mark = 'unsure';
	marked.steps[1].decision.mark = 'certain';
	assert.deepEqual([said(0, marked).said[0], said(1, marked).said[0]], ['You chose Surf (marked "unsure")', 'You chose Ice Beam']);
	// not seen (the timer chose), read from the battle: said as that, and neither agreement nor disagreement
	assert.deepEqual(said(2), { kind: 'read', said: ['You chose switch to Zapdos (Zap)', 'read from the battle, not a click · our pick was switch to Zapdos (Zap) (100%)'] });
	assert.equal(LB.disagreed(c.steps[2]), false);
	// seen, with no advice: the saved reason
	assert.deepEqual(said(3), { kind: 'noadvice', said: ['You chose move 1', 'no advice at this choice: the box at http://box.example:9371 did not answer (timeout)'] });
	// not seen at all
	assert.deepEqual(said(4), { kind: 'unseen', said: ['Your choice was not seen', 'our pick was Surf (50%)'] });
	// the owner's forfeit, at the last choice
	assert.deepEqual(said(5), { kind: 'unseen', said: ['You forfeited here', 'our pick was Ice Beam (25%)'] });
	// whatever version wrote the file, its `seen`, `final`, `inferred` and `agreed` are taken as they are
	const old = fresh();
	Object.assign(old.steps[0].decision, { seen: false, final: null, agreed: null, inferred: 'move icebeam' });
	assert.deepEqual(said(0, old), { kind: 'read', said: ['You chose Ice Beam', 'read from the battle, not a click · our pick was Surf (50%)'] });
	Object.assign(old.steps[1].decision, { choices: [{ seq: 1, text: '/choose switch 2|4', token: 'switch Zap', outcome: 'refused' }], seen: false, final: null, agreed: null });
	assert.deepEqual(said(1, old).said, ['The server refused switch to Zapdos (Zap)', 'our pick was Surf (50%)']);
	// nothing here says which choice was better
	assert.doesNotMatch(JSON.stringify(c.steps.map((_, i) => said(i))), /better|should|mistake|wrong|correct/i);
});

test('"They did", with what was expected and its percentage; "What followed", in plain words', () => {
	const c = fixture.lookback;
	// from the NEXT step's saved last-turn data
	assert.deepEqual(LB.they(c, 0), { said: ['They used Spikes (60%)', 'as expected'], hit: true });
	assert.deepEqual(LB.they(c, 1), { said: ['They used Drill Peck (30%)', 'expected Spikes (60%)'], hit: false });
	assert.deepEqual(LB.they(c, 2), { said: ['They had no choice here', 'you were replacing a Pokémon'], hit: null });
	// with no such data in the next step: the battle's own lines, against this step's own saved expectation
	assert.deepEqual(LB.they(c, 4), { said: ['They used Seismic Toss', 'expected Soft-Boiled (70%)'], hit: false });
	assert.deepEqual(LB.they(c, 3), { said: ['They switched to Blissey', null], hit: null });
	assert.deepEqual(LB.they(c, 5), { said: ['They did not act before the game ended', null], hit: null });
	assert.deepEqual(LB.followed(c, 1), ['Our Pert used Ice Beam', '(super effective)', 'Their Skarmory went down to 20/100', 'Their Skarmory used Drill Peck', '(a critical hit)', 'Our Pert went down to 0 fnt', 'Our Pert fainted']);
	assert.deepEqual(LB.followed(c, 2), ['Our Zap (Zapdos) came in at 100/100', 'Our Zap went down to 88/100 (from Spikes)']);
	assert.deepEqual(LB.followed(c, 5), ['Me forfeited.', 'Opponent won the game']);
	assert.doesNotMatch(c.steps.flatMap((_, i) => LB.followed(c, i)).join('\n'), /^\||\|request|p[12]a?:/m, 'never a raw line of the battle');
});

test('next disagreement: the next choice that was SEEN and was not our pick; an unseen one is skipped', () => {
	const c = fresh();
	assert.deepEqual([-1, 0, 1, 2].map((from) => LB.nextDisagreement(c, from)), [1, 1, -1, -1]);
	// a later choice that was not seen but differs (read from the battle) is not one; a seen one after it is
	Object.assign(c.steps[2].decision, { inferred: 'move surf', agreed_inferred: false });
	Object.assign(c.steps[4].decision, { seen: true, final: 'move icebeam', agreed: false });
	assert.deepEqual([1, 2, 4].map((from) => LB.nextDisagreement(c, from)), [4, 4, -1]);
});

test('the first page: the counts, and the three largest moves of the win estimate between consecutive choices', () => {
	const m = LB.summary(fixture.lookback);
	assert.deepEqual({ turns: m.turns, marked: m.marked, choices: m.choices, judged: m.judged, ours: m.ours, unseen: m.unseen, read: m.read, noAdvice: m.noAdvice, disagreements: m.disagreements },
		{ turns: 5, marked: true, choices: 6, judged: 2, ours: 1, unseen: 3, read: 1, noAdvice: 1, disagreements: 1 });
	assert.deepEqual(LB.countsInWords(m), ['1 of 2 choices were our pick.', '3 choices were not seen (1 read from the battle, not a click): neither agreement nor disagreement.', '1 choice had no advice.']);
	// win: 0.55, 0.48, 0.31, (none), 0.62, 0.40 -> the moves between neighbours that both have one, largest first
	assert.deepEqual(plain(m.moves), [{ i: 4, from: 0.62, to: 0.4 }, { i: 1, from: 0.48, to: 0.31 }, { i: 0, from: 0.55, to: 0.48 }]);
	assert.deepEqual(LB.winLine(fixture.lookback).map((p) => p.i), [0, 1, 2, 4, 5]);
	const more = fresh();
	more.steps[3].advice = { status: 'ok', win: 0.9, pick: null };
	assert.deepEqual(LB.summary(more).moves.map((x) => x.i), [2, 3, 4], 'only three, the largest');
	// the mark: the last one counts
	const off = fresh();
	off.marks.push({ k: 'mark', on: 'game', mark: 'inconclusive', set: false });
	assert.equal(LB.summary(off).marked, false);
});

// ---------------------------------------------------------------------------------------------- the notes
test('a typed reason and an answer are `note` events after the end, chained from the stored record; the last counts, an empty one withdraws', async () => {
	const g = await play();
	const ev = eventsOf(g.pieces);
	const end = ev.findIndex((e) => e.k === 'end');
	const notes = ev.filter((e) => e.k === 'note');
	assert.ok(notes.every((e) => e.seq > ev[end].seq), 'always after the end');
	assert.deepEqual(notes[0], { seq: notes[0].seq, k: 'note', t: 202, on: 'decision', rqid: 4, turn: 2, text: 'I wanted the freeze', why: 'reason' });
	assert.deepEqual(notes[2], { seq: notes[2].seq, k: 'note', t: 204, on: 'decision', rqid: 9, turn: 4, text: 'I was away from the screen', why: 'answer', asked: { id: ASK.id, text: ASK.text } });
	// each in a piece of its own, chained on the piece before (the box checks the same as it writes: `saved_games_test.py`)
	const tail = g.pieces.slice(-5);
	assert.deepEqual(tail.map((p) => p.body.split('\n').filter(Boolean).length), [1, 1, 1, 1, 1]);
	tail.forEach((p, i) => assert.equal(p.prev, g.pieces[g.pieces.length - 5 + i - 1].sha256));
	assert.deepEqual(ev.map((e) => e.seq), ev.map((_, i) => i));
	// the reading rule, on the copy: the last reason of a request counts; the answer was withdrawn
	const c = fixture.lookback;
	assert.equal(LB.noteOf(c.steps[1], 'reason'), 'Ice Beam for the freeze: Surf does not KO either');
	assert.equal(LB.noteOf(c.steps[4], 'answer', ASK.id), '');
	assert.equal(LB.noteOf(c.steps[4], 'answer', 'another-question'), '');
	assert.equal(LB.noteOf(c.steps[0], 'reason'), '');
	// a note's shape: as typed, at most 500 characters; an answer carries the question as it was shown
	assert.deepEqual(LB.noteEvent({ rqid: 4, turn: 2, text: `  ${'x'.repeat(600)}`, why: 'reason' }), { on: 'decision', rqid: 4, turn: 2, text: `  ${'x'.repeat(498)}`, why: 'reason' });
	assert.deepEqual(LB.noteEvent({ rqid: 9, turn: 4, text: 'so', why: 'answer', asked: { ...ASK, more: 1 } }), { on: 'decision', rqid: 9, turn: 4, text: 'so', why: 'answer', asked: { id: ASK.id, text: ASK.text } });
	for (const bad of [{ rqid: '4', turn: 2, text: 'x', why: 'reason' }, { rqid: 4, turn: 2, text: 'x', why: 'because' }, { rqid: 4, turn: 2, text: 5, why: 'reason' }, { rqid: 9, turn: 4, text: 'x', why: 'answer' },
		{ rqid: 9, turn: 4, text: 'x', why: 'answer', asked: { id: 'Not An Id', text: 'q' } }]) assert.equal(LB.noteEvent(bad), null);
	// what cannot be saved is answered false and writes nothing: no such game, saving off, a battle's address in the words
	const before = g.pieces.length;
	assert.equal(await g.saver.noteEnded('0'.repeat(20), { at: 300, on: 'decision', rqid: 4, turn: 2, text: 'x', why: 'reason' }), false);
	assert.equal(await g.saver.noteEnded(g.id, { at: 301, on: 'decision', rqid: 4, turn: 2, text: 'see battle-gen3ou-12345', why: 'reason' }), false);
	g.saver.configure({ on: false, token: '' });
	assert.equal(await g.saver.noteEnded(g.id, { at: 302, on: 'decision', rqid: 4, turn: 2, text: 'x', why: 'reason' }), false);
	assert.equal(g.pieces.length, before);
	assert.equal(await g.saver.takesAfterEnd(g.id), false);
	// a note never goes into a game that is still being played
	const live = saverOver({ m: new Map(), get: async () => undefined, put: async () => {}, del: async () => {}, keys: async () => [] }, []);
	live.in('b', () => ({ side: 'p1', name: 'Me', playing: true, ended: false, server: 'public', room: 'battle-gen3ou-1' }), { page: 'p', pseq: 1, at: 1, c: 1, lines: ['|init|battle', '|t:|1', '|turn|1'] });
	assert.equal(await live.noteEnded(live.gameOf('b') ?? 'x', { at: 2, on: 'decision', rqid: 2, turn: 1, text: 'x', why: 'reason' }), false);
});

test('the box\'s one question is taken only when it is one', () => {
	assert.deepEqual(LB.ask({ ...ASK, extra: 'dropped' }), ASK);
	for (const bad of [null, 'q', { ...ASK, id: 'Has Spaces' }, { ...ASK, id: 'x'.repeat(41) }, { ...ASK, rqid: '9' }, { ...ASK, text: '' }, { ...ASK, text: 'x'.repeat(301) }]) assert.equal(LB.ask(bad), null);
});

// ---------------------------------------------------------------------------------------------- Showdown's own picture
test('the picture\'s line says where Showdown\'s picture is against the choice on screen, whatever it is', () => {
	const st = LB.steps(fixture.lookback);
	const line = (i, pic, more = {}) => LB.pictureLine({ st: st[i] ?? null, room: 'battle-gen3ou-77', pic, ...more });
	// at the turn (the read-back after a step)
	assert.deepEqual(line(0, { ok: true, turn: 1, paused: true, by: 'goto' }), { text: 'Showdown\'s picture shows the start of turn 1.', tone: 'ok' });
	// a replacement inside a turn: the picture can only show the start of that turn, and the panel says so
	assert.deepEqual(line(2, { ok: true, turn: 2, paused: true, by: 'goto' }), { text: 'Showdown\'s picture shows the start of turn 2; this choice came after Pert fainted.', tone: 'warn' });
	assert.equal(LB.pictureLine({ st: { ...st[2], after: null }, room: 'r', pic: { ok: true, turn: 2, by: 'goto' } }).text, 'Showdown\'s picture shows the start of turn 2; this choice came later in that turn.');
	// not at the turn
	assert.deepEqual(line(3, { ok: true, turn: 2, atStart: true, paused: true, by: 'moved' }), { text: 'Showdown\'s picture is at turn 2.', tone: 'warn' });
	assert.deepEqual(line(3, { ok: false, why: 'the picture did not reach the turn in time', turn: 2 }), { text: 'Showdown\'s picture is at turn 2, not turn 3: the picture did not reach the turn in time.', tone: 'warn' });
	// not moved, and why
	assert.deepEqual(line(3, { ok: false, why: 'the battle is not over' }), { text: 'Showdown\'s picture was not moved: the battle is not over.', tone: 'warn' });
	assert.deepEqual(line(3, null, { late: true }), { text: 'Showdown\'s picture was not moved: the page did not answer.', tone: 'warn' });
	// the room is gone from the page
	assert.deepEqual(line(3, { ok: false, why: 'not available here' }), { text: 'Showdown\'s picture of this game is no longer on this page.', tone: 'warn' });
	assert.deepEqual(line(-1, { ok: false, why: 'not available here' }), { text: 'Showdown\'s picture of this game is no longer on this page.', tone: 'warn' });
	// the person moved it with Showdown's own controls: inside a turn, playing, at the end
	assert.equal(line(3, { ok: true, turn: 3, atStart: false, paused: true, by: 'moved' }).text, 'Showdown\'s picture is inside turn 3.');
	assert.equal(line(3, { ok: true, turn: 3, atStart: false, paused: false, by: 'moved' }).text, 'Showdown\'s picture is playing turn 3.');
	assert.equal(line(5, { ok: true, turn: 5, atStart: false, atEnd: true, paused: true, by: 'moved' }).text, 'Showdown\'s picture is at the end of the game (turn 5).');
	assert.equal(line(3, { ok: true, turn: 3, atStart: true, paused: true, by: 'moved' }).text, 'Showdown\'s picture shows the start of turn 3.');
	// alone (after a reload, the room closed): one line; while an answer is on its way and on the first page, nothing
	assert.deepEqual(LB.pictureLine({ st: st[0], room: null, pic: null }), { text: 'This look-back works alone: the battle of this game is not open on this page, so Showdown\'s picture is not moved.', tone: 'off' });
	assert.equal(line(3, null), null);
	assert.equal(line(-1, { ok: true, turn: 4, atStart: true, by: 'moved' }), null);
});

// ---------------------------------------------------------------------------------------------- the panel in that mode
class El {
	constructor(tag) { Object.assign(this, { tag, kids: [], attrs: {}, dataset: {}, style: {}, className: '', classList: { toggle() {} } }); }
	append(...kids) { this.kids.push(...kids); }
	replaceChildren(...kids) { this.kids = kids; }
	querySelector(sel) { return this.all(sel.slice(1))[0] ?? null; }
	querySelectorAll(tag) { return this.find((e) => e.tag === tag); }
	setAttribute(k, v) {
		this.attrs[k] = v;
		if (k === 'class') this.className = v;
	}
	/** (the win estimate's drawing: at 100 from the page's left edge, as large as it was drawn) */
	getBoundingClientRect() { return { left: 100, top: 200, width: this.attrs.width, height: this.attrs.height }; }
	removeEventListener(type, f) { if (this.on?.[type] === f) delete this.on[type]; }
	addEventListener(type, f) { (this.on ??= {})[type] = f; }
	get text() { return this.kids.map((k) => (typeof k === 'string' ? k : k.text)).join(''); }
	all(cls) { return this.find((e) => e.className.split(' ').includes(cls)); }
	find(test) { return this.kids.flatMap((k) => (typeof k === 'string' ? [] : [...(test(k) ? [k] : []), ...k.find(test)])); }
}
/**
 * The panel's own code on a stand-in for the page. Everything a calculation, a decoder or a call to the box would need
 * is a trap here: touching it throws. `said`: every word the panel hands the page's script (`on.*`), in order.
 */
function lookPanel({ copy = fresh(), room = 'battle-gen3ou-77', more = undefined, canNote = true, canMark = true, last = true, cols = 2, dense = 'roomy', tall = 500, world = {} } = {}) {
	const trap = (name) => ({ get() { throw new Error(`the look-back touched ${name}`); } });
	const page = { document: { createElement: (t) => new El(t) }, console, setTimeout: () => 0, clearTimeout() {}, ...world };
	Object.defineProperties(page, { fetch: trap('fetch'), chrome: trap('chrome'), WebAssembly: trap('WebAssembly'), indexedDB: trap('indexedDB'), XMLHttpRequest: trap('XMLHttpRequest'), WebSocket: trap('WebSocket'),
		Worker: trap('Worker'), Gen3Calc: trap('the calculation'), Gen3Decoder: trap('the decoder') });
	page.globalThis = page;
	for (const f of ['numbers.js', 'rules.js', 'health.js', 'lookback.js', 'panel.js']) vm.runInNewContext(fs.readFileSync(new URL(`../extension/${f}`, import.meta.url), 'utf8'), page);
	const said = [];
	const on = new Proxy({}, { get: (_, name) => (...a) => void said.push([name, ...a]) });
	const p = new page.Gen3Panel(on, '1.4.0', { home: true });
	p.el = new El('div');
	p.dense = dense;
	const lay = { cols, width: cols === 2 ? 700 : 350, left: 700, top: 56, anchor: 'right' };
	// (`tall`: how much window the panel stands in; the line's height is the first `drawLook` would try, or the drag's own)
	p.draw = () => {
		if (!p.lb) return void (p.drawnWithout = true);
		p.lb.chart = p.scrub ? p.scrub.height : page.Gen3Lookback.chartHeights(tall, { short: ['tight', 'tiny', 'bare'].includes(p.dense), first: p.lb.at < 0 })[0];
		p.paintLook(600, 0, lay);
	};
	p.openLook({ game: copy.game, room });
	const n = said.at(-1)[1].n;
	p.look({ n, game: copy.game, copy, room, last, canMark, canNote, ...(more ? { more } : {}) });
	return { p, page, said, n, el: p.el, at: () => p.el.all('at')[0].text, key: (key, target = p.el) => {
		const e = { type: 'keydown', key, composedPath: () => [target, p.el], stopped: 0, prevented: 0, stopImmediatePropagation() { e.stopped++; }, preventDefault() { e.prevented++; } };
		p.keys(e);
		return e;
	}, nav: (name) => p.el.find((e) => e.attrs['data-nav'] === name)[0], data: (k) => p.el.find((e) => e.attrs[k] !== undefined) };
}

test('the look-back opens on its first page, under a band that says what it is; back, forward, the arrow keys', () => {
	const { p, el, said, at, key, nav, data } = lookPanel();
	assert.equal(el.all('band')[0].text, 'Looking back: your last gameClose');
	assert.equal(el.all('turn')[0].text, 'Looking back');
	assert.equal(el.dataset.lookback, '1');
	assert.equal(at(), 'Summary (6 choices)');
	// the first page: the result and how it ended, the mark, the counts, the largest moves as links
	const sm = data('data-summary')[0];
	assert.match(sm.text, /^This game5 turns, 6 choicesLost, you forfeited\.Marked inconclusive: neither a win nor a loss\. Remove the mark1 of 2 choices were our pick\.3 choices were not seen \(1 read from the battle, not a click\): neither agreement nor disagreement\.1 choice had no advice\.$/);
	assert.deepEqual(data('data-move').map((x) => x.text), ['After turn 4 (choice 5 of 6): 62% → 40%', 'After turn 2 (choice 2 of 6): 48% → 31%', 'After turn 1 (choice 1 of 6): 55% → 48%']);
	data('data-move')[1].find((e) => e.tag === 'button')[0].on.click();
	assert.equal(at(), 'Turn 2 (choice 2 of 6)');
	nav('summary').on.click();
	// forward and back, by the buttons and by the keys; at the ends a button is off and a key does nothing
	assert.equal(nav('back').attrs.disabled, '');
	nav('forward').on.click();
	assert.equal(at(), 'Turn 1 (choice 1 of 6)');
	const right = key('ArrowRight');
	assert.equal(at(), 'Turn 2 (choice 2 of 6)');
	assert.deepEqual([right.stopped, right.prevented], [1, 1], 'the key is kept from reaching Showdown');
	key('ArrowRight');
	assert.equal(at(), 'Turn 2 (choice 3 of 6)', 'the replacement is a step of its own');
	key('ArrowLeft');
	nav('back').on.click();
	assert.equal(at(), 'Turn 1 (choice 1 of 6)');
	key('End');
	assert.equal(at(), 'Turn 5 (choice 6 of 6)');
	assert.equal(nav('forward').attrs.disabled, '');
	key('ArrowRight');
	assert.equal(at(), 'Turn 5 (choice 6 of 6)');
	key('Home');
	assert.equal(at(), 'Summary (6 choices)');
	// a key pressed elsewhere on the page is not the look-back's; one typed in a field moves the caret, not the step, and still does not reach Showdown
	const outside = { type: 'keydown', key: 'ArrowRight', composedPath: () => [{}], stopImmediatePropagation() { throw new Error('not ours'); }, preventDefault() {} };
	p.keys(outside);
	assert.equal(at(), 'Summary (6 choices)');
	const typed = key('ArrowRight', { tagName: 'INPUT', dataset: {} });
	assert.deepEqual([at(), typed.stopped, typed.prevented], ['Summary (6 choices)', 1, 0]);
	// each step asked Showdown's picture to go to the step's turn, and nothing else was said to the page's script
	assert.deepEqual(said.map(([name, m]) => (name === 'picture' ? `picture ${m.t} ${m.turn ?? ''}`.trim() : name)), ['look', 'picture watch', 'picture where', 'picture goto 2', 'picture goto 1', 'picture goto 2', 'picture goto 2',
		'picture goto 2', 'picture goto 1', 'picture goto 5']);
	assert.ok(said.filter(([name]) => name === 'picture').every(([, m]) => m.room === 'battle-gen3ou-77'));
});

test('a step is drawn from the last `shown` of its request by the panel\'s own code, and from nothing else', () => {
	const { el, said, key, page } = lookPanel();
	// (the copy is read while looking back, never made again: its makers are counted from here on)
	const calls = [];
	for (const name of ['copy', 'reduce']) {
		const real = page.Gen3Lookback[name];
		page.Gen3Lookback[name] = (...a) => (calls.push(name), real(...a));
	}
	said.length = 0;
	key('ArrowRight');
	// the panel as it was: our pick with the LAST shown's figures (the earlier drawing of the request gave Surf 40%), their expected moves
	const now = el.all('now')[0];
	assert.match(now.text, /Our pickwe win 55% \(estimate\)Surf50%.*Switch to Zapdos \(Zap\)25%.*Ice Beam25%/s);
	assert.match(now.text, /What they will do this turn.*Spikes.*60%.*Drill Peck.*30%/s);
	assert.doesNotMatch(now.text, /40%|You have chosen/, 'not an earlier drawing, and not a live turn\'s words');
	// under it, the three plain lines
	assert.deepEqual(el.find((e) => e.attrs['data-line']).map((e) => e.text), ['You chose Surf · our pick too', 'They used Spikes (60%) · as expected', 'What followed: ']);
	assert.deepEqual(el.all('wf').map((e) => e.text), ['Our Pert used Surf', 'Their Skarmory went down to 60/100', 'Their Skarmory used Spikes', 'Spikes went up on our side']);
	// the reference beside it, as it was shown; the foot names the model of that choice
	assert.match(el.all('body')[0].text, /Their team.*Their sets.*As the panel showed it at this choice/s);
	assert.equal(el.all('foot')[0].text, 'M, on the box, at this choice');
	// every step of the game, forward and back: nothing is asked of the core or the box, nothing is calculated or decoded
	// (their means are traps on this page: touching one throws), and the copy is read, never made again
	for (const k of ['ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft']) key(k);
	assert.deepEqual([...new Set(said.map(([name, m]) => `${name} ${m.t}`))], ['picture goto'], 'the one thing said to the page: Showdown\'s picture, go to this turn');
	assert.deepEqual(calls, []);
	// a choice with no advice says so with the saved reason; a replacement shows the panel as it was then
	key('End');
	key('ArrowLeft');
	key('ArrowLeft');
	assert.equal(el.find((e) => e.attrs['data-noadvice'])[0].text, 'No advice at this choice: the box at http://box.example:9371 did not answer (timeout).');
	assert.match(el.all('body')[0].text, /^The choices/, 'with no reference to show, the list of the choices stands beside it');
	key('ArrowLeft');
	assert.match(el.all('now')[0].text, /Switch to Zapdos \(Zap\)100%.*You are replacing a Pokémon, so they have no move to choose now\./s);
	assert.deepEqual(el.find((e) => e.attrs['data-line']).slice(0, 2).map((e) => e.text), ['You chose switch to Zapdos (Zap) · read from the battle, not a click · our pick was switch to Zapdos (Zap) (100%)',
		'They had no choice here · you were replacing a Pokémon']);
	// a choice made while Guess first hid our pick shows no pick, and no button to guess with
	const hid = fresh();
	Object.assign(hid.steps[0].shown, { hidden: true, pick: null, intent: null, options: [{ key: 'move:spikes', label: 'Spikes', seen: false }] });
	const h = lookPanel({ copy: hid });
	h.key('ArrowRight');
	assert.match(h.el.all('now')[0].text, /Our pickHidden at this choice: Guess first was on, and you had not guessed\./);
	assert.equal(h.el.all('opts').length, 0);
});

test('a step leaves out the live panel\'s "last turn" line: the step before shows that choice', () => {
	const copy = fresh();
	const last = { turn: 1, theirs: { text: 'used Spikes', modelP: 0.6, modelHit: true, model: 'Spikes', modelTopP: 0.6 }, ours: { chose: 'Surf', same: true, pick: 'Surf', pickP: 0.5 } };
	copy.steps[1].shown.last = last;
	const { p, el, key } = lookPanel({ copy });
	key('ArrowRight');
	key('ArrowRight');
	assert.equal(el.all('at')[0].text, 'Turn 2 (choice 2 of 6)');
	// the saved data holds the line, and the live panel's own code draws it from that data ...
	assert.match(p.lastTurn(copy.steps[1].shown).text, /They used Spikes \(60%\).*as expected.*You chose Surf.*our pick too/s);
	// ... but the look-back does not: this choice is said once, under "This choice"
	assert.equal(el.all('lt').length, 0);
	assert.doesNotMatch(el.all('now')[0].text, /You chose Surf/);
	assert.match(el.all('now')[0].text, /Our pick/);
});

test('in one column the decision alone is the part that never scrolls; the three lines head what scrolls; a short window gives up the win line', () => {
	const one = lookPanel({ cols: 1, dense: 'normal' });
	one.key('ArrowRight');
	assert.equal(one.el.dataset.cols, 1);
	assert.match(one.el.all('now')[0].text, /^Our pick.*What they will do this turn/s);
	assert.equal(one.el.all('now')[0].all('three').length, 0, 'the pinned decision is the decision, complete, as beside a live battle');
	assert.match(one.el.all('body')[0].text, /^This choicefrom the saved gameYou chose Surf · our pick too.*Their team/s);
	assert.equal(one.el.all('wl').length, 1);
	// two columns: the three lines stand under the decision, in its own column
	const two = lookPanel();
	two.key('ArrowRight');
	assert.equal(two.el.all('now')[0].all('three').length, 1);
	assert.equal(two.el.all('body')[0].all('three').length, 0);
	// a short window: no win line at a step (the decision has its room); the first page keeps it
	const short = lookPanel({ cols: 1, dense: 'tight' });
	assert.equal(short.el.all('wl').length, 1);
	short.key('ArrowRight');
	assert.equal(short.el.all('wl').length, 0);
	assert.equal(short.el.all('at')[0].text, 'Turn 1 (choice 1 of 6)');
});

test('next disagreement goes to the right choice; the choice on screen is marked on the win estimate\'s line', () => {
	const { el, at, nav, data, p } = lookPanel();
	nav('disagreement').on.click();
	assert.equal(at(), 'Turn 2 (choice 2 of 6)');
	assert.equal(nav('disagreement'), undefined, 'no later choice was seen and differed (the unseen ones are skipped)');
	assert.match(el.all('nav')[1].text, /no later disagreement/);
	// the line: a point for each choice with an estimate; the one on screen marked (a click on it: the slider's tests)
	const points = () => data('data-choice').filter((e) => e.tag === 'circle');
	assert.deepEqual(points().map((e) => e.attrs['data-choice']), [0, 1, 2, 4, 5]);
	assert.deepEqual(data('data-here').map((e) => e.attrs['data-here']), [1]);
	assert.match(el.all('cap2')[0].text, /We win \(estimate\), choice by choice48% here/);
	p.lookGo(4);
	assert.equal(at(), 'Turn 4 (choice 5 of 6)');
	assert.deepEqual(data('data-here').map((e) => e.attrs['data-here']), [4]);
	// the list of choices (beside the first page): one line each, the disagreement marked, a click goes there
	p.lookGo(-1);
	const rows = el.all('crow');
	assert.deepEqual(rows.map((r) => r.text), ['T1=Surf', 'T2≠Ice Beam · our pick was Surf (50%)', 'T2·switch to Zapdos (Zap)', 'T3–move 1', 'T4·Your choice was not seen', 'T5·You forfeited here']);
	rows[2].on.click();
	assert.equal(at(), 'Turn 2 (choice 3 of 6)');
});

// ---------------------------------------------------------------------------------------------- the slider
test('the line\'s scale is fixed at 0 to 100, tall enough to see a rise; a place on it is the nearest choice, never outside the game', () => {
	const c = LB.chart(600, 132, 11);
	assert.ok(c.y(0.6) - c.y(0.93) > 35, `60% to 93% is ${c.y(0.6) - c.y(0.93)} px`);
	assert.equal(c.y(1) + c.y(0), 132, 'the same margin above 100 as under 0');
	assert.equal(c.y(0.5), 66);
	for (const [w, h, n] of [[600, 132, 11], [324, 36, 59], [324, 96, 2]]) {
		const g = LB.chart(w, h, n);
		for (let i = 0; i < n; i++) assert.equal(g.at(g.x(i)), i, `${w} x ${h}, choice ${i} of ${n}`);
		assert.deepEqual([g.at(-500), g.at(0), g.at(w), g.at(w + 500)], [0, 0, n - 1, n - 1], 'past an end: that end');
		// it turns over half way between two choices
		assert.deepEqual([g.at((g.x(0) + g.x(1)) / 2 - 1), g.at((g.x(0) + g.x(1)) / 2 + 1)], [0, 1]);
	}
	// a tall line names 100, 50 and 0; the low one has no room for it
	assert.deepEqual([LB.chart(600, 64, 9).named, LB.chart(600, 36, 9).named], [true, false]);
});

test('how tall the line is: by the window; in a short one it gives way before the decision; never lower than before 1.4.7 where it stood', () => {
	const at = (room, short, first) => LB.chartHeights(room, { short, first });
	assert.deepEqual([1320, 850, 700, 500].map((r) => at(r, false, false)), [[132, 96, 64, 36], [96, 64, 36], [64, 36], [36]]);
	// the few-line form of the decision: a low line only where the window has room, and none at all rather than a more compact decision
	assert.deepEqual([1320, 850, 700, 679, 400].map((r) => at(r, true, false)), [[132, 96, 64, 36, 0], [96, 64, 36, 0], [64, 36, 0], [0], [0]]);
	// the first page always has it
	assert.deepEqual([700, 400].map((r) => at(r, true, true)), [[64, 36], [36]]);
});

/** `lookPanel` with real pointer listeners on a stand-in for the window, and a clock and frames that go only when told. */
function slider(opts = {}) {
	const heard = new Map();
	const timers = new Map();
	let frames = [];
	let id = 0;
	const world = {
		addEventListener: (t, f) => heard.set(t, [...(heard.get(t) || []), f]), removeEventListener: (t, f) => heard.set(t, (heard.get(t) || []).filter((x) => x !== f)),
		setTimeout: (f, ms) => (timers.set(++id, { f, ms }), id), clearTimeout: (n) => void timers.delete(n),
		requestAnimationFrame: (f) => (frames.push([++id, f]), id), cancelAnimationFrame: (n) => void (frames = frames.filter(([k]) => k !== n)),
	};
	const x = lookPanel({ ...opts, world });
	const captured = [];
	const focused = [];
	Object.assign(x.el, { setPointerCapture: (n) => captured.push(n), hasPointerCapture: (n) => captured.includes(n), releasePointerCapture: (n) => captured.splice(captured.indexOf(n), 1), focus: () => focused.push('panel') });
	const G = LB.chart(676, opts.tall >= 1100 ? 132 : 36, 6);         // (two columns, 700 wide: the line is 676 px)
	const px = (i) => 100 + G.x(i);
	const sl = () => x.el.find((e) => e.attrs['data-slider'] !== undefined)[0];
	const event = (more) => ({ pointerId: 7, isPrimary: true, button: 0, buttons: 1, pointerType: 'mouse', clientY: 0, target: x.el, ...more });
	const fire = (type, more) => { for (const f of [...(heard.get(type) || [])]) f(event(more)); };
	const frame = () => { const now = frames; frames = []; for (const [, f] of now) f(); };
	x.said.length = 0;
	return { ...x, captured, focused, sl, px, event, fire, frame, timers, live: () => ['pointermove', 'pointerup', 'pointercancel'].map((t) => (heard.get(t) || []).length),
		press: (i, more) => sl().on.pointerdown(event({ clientX: px(i), ...more })), move: (i, more) => { fire('pointermove', { clientX: px(i), ...more }); frame(); },
		up: (i) => fire('pointerup', { clientX: px(i), buttons: 0 }), rest: () => { const [[k, t]] = [...timers]; timers.delete(k); t.f(); return t.ms; },
		turns: () => x.said.filter(([name, m]) => name === 'picture' && m.t === 'goto').map(([, m]) => m.turn) };
}

test('the dot dragged along the line steps from choice to choice, the panel\'s text with it; Showdown\'s picture moves once it is let go', () => {
	const s = slider();
	assert.equal(s.at(), 'Summary (6 choices)');
	s.press(0);
	assert.deepEqual(s.captured, [7], 'the pointer is captured by the panel\'s own box, which every step leaves in place');
	assert.deepEqual(s.focused, ['panel'], 'the arrow keys go on from here');
	s.frame();
	assert.equal(s.at(), 'Turn 1 (choice 1 of 6)');
	const chose = () => s.el.find((e) => e.attrs['data-line'] === 'chose')[0].text;
	const seen = [[s.at(), chose()]];
	for (const i of [1, 2, 3, 4]) {
		s.move(i);
		seen.push([s.at(), chose()]);
	}
	// every choice on the way, a replacement inside a turn and one with no advice (and no point on the line) among them
	assert.deepEqual(seen.map(([a]) => a), ['Turn 1 (choice 1 of 6)', 'Turn 2 (choice 2 of 6)', 'Turn 2 (choice 3 of 6)', 'Turn 3 (choice 4 of 6)', 'Turn 4 (choice 5 of 6)']);
	assert.equal(new Set(seen.map(([, c]) => c)).size, 5, 'the panel\'s text is each choice\'s own');
	assert.match(seen[1][1], /^You chose Ice Beam · our pick was Surf/);
	assert.deepEqual(s.turns(), [], 'the picture is not asked for anything while the dot moves');
	s.up(4);
	assert.deepEqual(s.turns(), [4], 'let go: the picture goes to that choice\'s turn, once');
	assert.deepEqual([s.p.scrub, s.captured.length, s.live(), s.timers.size], [null, 0, [0, 0, 0], 0], 'nothing of the drag is left');
	s.fire('pointermove', { clientX: s.px(1) });
	s.frame();
	assert.equal(s.at(), 'Turn 4 (choice 5 of 6)', 'the pointer moves on: the dot does not');
	// it was never a drag of the panel
	assert.deepEqual([s.p.at, s.p.dragging, s.p.moving], [null, undefined, undefined]);
	// a click is a press and a letting go: the nearest choice, and the picture
	s.press(1);
	s.up(1);
	assert.equal(s.at(), 'Turn 2 (choice 2 of 6)');
	assert.deepEqual(s.turns(), [4, 2]);
	// ... and the keys go on from there
	s.key('ArrowRight');
	assert.equal(s.at(), 'Turn 2 (choice 3 of 6)');
	s.key('Home');
	assert.equal(s.at(), 'Summary (6 choices)');
	s.key('End');
	assert.equal(s.at(), 'Turn 5 (choice 6 of 6)');
});

test('many moves within a frame are one drawing; the picture follows in mid-drag only once the dot has rested, and never pulls the dot', () => {
	const s = slider();
	let drawn = 0;
	const draw = s.p.draw;
	s.p.draw = () => (drawn++, draw());
	s.press(0);
	for (const i of [1, 2, 3, 4, 5, 4]) s.fire('pointermove', { clientX: s.px(i) });
	assert.equal(drawn, 0);
	s.frame();
	assert.deepEqual([drawn, s.at()], [1, 'Turn 4 (choice 5 of 6)']);
	assert.equal(s.timers.size, 1);
	assert.ok(s.rest() >= 200, 'a brief rest, not none');
	assert.deepEqual(s.turns(), [4]);
	const asked = s.said.at(-1)[1];
	// the hand goes on before the picture has answered; its answer, and its own word that it moved, leave the dot where the hand has it
	s.move(1);
	s.p.pictureAt({ t: 'at', n: asked.n, room: 'battle-gen3ou-77', ok: true, turn: 4, paused: true });
	assert.equal(s.at(), 'Turn 2 (choice 2 of 6)');
	assert.equal(s.el.all('picl')[0].text, 'Showdown\'s picture is at turn 4.', 'and the panel says that the picture is elsewhere');
	s.p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 5, atStart: false, paused: false, atEnd: false, moving: false, last: 5 });
	assert.equal(s.at(), 'Turn 2 (choice 2 of 6)');
	s.up(1);
	assert.deepEqual(s.turns(), [4, 2]);
	// let go where it rested: the picture is there already and is not asked again
	s.press(3);
	s.frame();
	s.rest();
	s.up(3);
	assert.deepEqual(s.turns(), [4, 2, 3]);
});

test('the drag survives what may end it: past the ends, Escape, a lost pointer, a button let go unheard, a new battle', () => {
	// far outside the line, to either side: the first and the last choice
	let s = slider();
	s.press(2);
	s.fire('pointermove', { clientX: -4000, clientY: 9000 });
	s.frame();
	assert.equal(s.at(), 'Turn 1 (choice 1 of 6)');
	s.fire('pointermove', { clientX: 9000, clientY: -50 });
	s.frame();
	assert.equal(s.at(), 'Turn 5 (choice 6 of 6)');
	// another pointer's events are not this drag's, nor does a second one begin another
	s.fire('pointermove', { clientX: s.px(1), pointerId: 8 });
	s.fire('pointerup', { clientX: s.px(1), pointerId: 8 });
	s.press(1, { pointerId: 8 });
	s.frame();
	assert.deepEqual([s.at(), !!s.p.scrub, s.live()], ['Turn 5 (choice 6 of 6)', true, [1, 1, 1]]);
	// Escape, wherever the focus is: back to where the drag began; a key that is not Escape steps nothing meanwhile
	s = slider();
	s.key('ArrowRight');
	s.said.length = 0;
	s.press(3);
	s.frame();
	s.key('ArrowRight');
	assert.equal(s.at(), 'Turn 3 (choice 4 of 6)');
	const esc = { type: 'keydown', key: 'Escape', composedPath: () => [{}], stopped: 0, stopImmediatePropagation() { this.stopped++; }, preventDefault() {} };
	s.p.keys(esc);
	assert.deepEqual([s.at(), s.p.scrub, esc.stopped, s.turns()], ['Turn 1 (choice 1 of 6)', null, 1, []], 'the picture never moved, and is not moved');
	s.press(3);
	s.frame();
	s.rest();
	s.p.keys(esc);
	assert.deepEqual([s.at(), s.turns()], ['Turn 1 (choice 1 of 6)', [3, 1]], 'it had followed a rest: it goes back too');
	// the pointer is taken away: the dot stays where it was, and nothing listens any more
	for (const lose of [(x) => x.fire('pointercancel', {}), (x) => x.el.on.lostpointercapture(x.event({})), (x) => x.fire('pointermove', { buttons: 0, clientX: x.px(0) })]) {
		s = slider();
		s.press(1);
		s.move(4);
		lose(s);
		assert.deepEqual([s.at(), s.p.scrub, s.turns(), s.live(), s.timers.size], ['Turn 4 (choice 5 of 6)', null, [4], [0, 0, 0], 0]);
	}
	// a battle of your own starts in mid-drag: the look-back closes as it does without one, and the picture is asked nothing
	s = slider();
	s.press(1);
	s.move(4);
	s.fire('pointermove', { clientX: s.px(2) });
	s.p.view({ room: 'battle-gen3ou-91', status: 'reading', mine: true });
	s.frame();
	s.up(2);
	assert.deepEqual([s.p.lb, s.p.scrub, s.live(), s.timers.size, s.captured.length], [null, null, [0, 0, 0], 0, 0]);
	assert.deepEqual(plain(s.said), [['picture', { t: 'unwatch', room: 'battle-gen3ou-77' }]]);
	// not the main button: nothing begins
	s = slider();
	s.press(2, { button: 2 });
	assert.equal(s.p.scrub, null);
});

test('the line is a slider to a screen reader and to the keyboard: its range, its place, and its value in words', () => {
	const s = slider({ tall: 1300 });
	const said = () => ['role', 'tabindex', 'aria-valuemin', 'aria-valuemax', 'aria-valuenow', 'aria-valuetext'].map((k) => s.sl().attrs[k]);
	assert.deepEqual(said(), ['slider', 0, 0, 6, 0, 'Summary, before the first choice']);
	s.key('ArrowRight');
	assert.deepEqual(said().slice(4), [1, 'Turn 1 (choice 1 of 6): we win 55%']);
	// focused itself, up and down step too, as on any slider; elsewhere in the panel they do not
	s.key('ArrowUp', s.el);
	assert.equal(said()[4], 1);
	s.key('ArrowUp', { dataset: { slider: '' } });
	assert.equal(said()[4], 2);
	s.key('ArrowDown', { dataset: { slider: '' } });
	assert.equal(said()[4], 1);
	// a choice with no estimate has no dot; the upright line says where it is, and the words say the rest
	s.p.lookGo(3);
	assert.equal(said()[5], 'Turn 3 (choice 4 of 6): no win estimate');
	assert.deepEqual([s.data('data-here').length, s.data('data-at-choice').map((e) => e.attrs['data-at-choice'])], [0, [3]]);
	assert.match(s.el.all('cap2')[0].text, /no estimate here$/);
	assert.deepEqual(s.el.find((e) => e.tag === 'text').map((e) => e.text), ['100', '50', '0']);
});

test('a place for a report of the box\'s is drawn only when the game\'s data carries that key', () => {
	const none = lookPanel();
	assert.equal(none.el.all('rep').length, 0);
	none.key('ArrowRight');
	assert.equal(none.el.all('rep').length, 0, 'no placeholder, no empty heading');
	// the whole game's report on the first page; a choice's report under its three lines, only at that choice
	const some = lookPanel({ more: { luck: { title: 'Luck', lines: ['Two critical hits against you; none for you.'] }, turns: { 4: ['This turn\'s change: 12 points from the critical hit.'], 9: null, 11: { nothing: 'drawable' } } } });
	assert.deepEqual(some.el.all('rep').map((e) => e.text), ['LuckTwo critical hits against you; none for you.']);
	some.key('ArrowRight');
	assert.equal(some.el.all('rep').length, 0);
	some.key('ArrowRight');
	assert.deepEqual(some.el.all('rep').map((e) => e.text), ['This turn\'s change: 12 points from the critical hit.']);
	for (const k of ['End', 'ArrowLeft']) {
		some.key(k);
		assert.equal(some.el.all('rep').length, 0, 'a key that holds nothing drawable draws nothing');
	}
	assert.deepEqual([LB.report('one line'), LB.report(['a', '', 5, 'b']), LB.report({ title: 'T', lines: [] }), LB.report({ lines: ['x'] }), LB.report(7), LB.report(null)].map(plain),
		[{ title: null, lines: ['one line'] }, { title: null, lines: ['a', 'b'] }, null, { title: null, lines: ['x'] }, null, null]);
});

test('the box\'s review of the game: behind a click on the first page, as plain text; nothing at all without one', () => {
	assert.equal(lookPanel().el.find((e) => e.attrs['data-review']).length, 0);
	for (const none of ['', '  \n', 7, null, { lines: ['x'] }]) assert.equal(lookPanel({ more: { review: none } }).el.find((e) => e.attrs['data-review']).length, 0, JSON.stringify(none));
	const { el, key } = lookPanel({ more: { review: 'The game turned on turn 9.\n\n1. <b>Stay in</b> with Surf.\n' } });
	const at = () => el.find((e) => e.attrs['data-review'])[0];
	assert.deepEqual([at().attrs['data-review'], at().text], ['closed', 'Read the box\'s review of this game']);
	at().find((e) => e.tag === 'button')[0].on.click();
	assert.equal(at().attrs['data-review'], 'open');
	assert.equal(at().text, 'Hide the box\'s review of this gameThe game turned on turn 9.1. <b>Stay in</b> with Surf.', 'its own characters, never markup');
	key('ArrowRight');
	assert.equal(at(), undefined, 'it is of the whole game: not at a choice');
	assert.equal(LB.review('x'.repeat(7000))[0].length, 6000);
});

test('a reason is offered only at a choice that was seen and was not our pick; it and an answer to the box\'s question are saved as typed', () => {
	const { p, el, said, key, data } = lookPanel({ more: { ask: ASK } });
	// the first page says a question is waiting (it was withdrawn: still open), with a link to its choice
	assert.equal(data('data-waiting')[0].text, 'One question from the box is waiting: Turn 4 (choice 5 of 6).');
	const field = (k) => el.find((e) => e.tag === 'input' && e.attrs['data-note'] === k)[0];
	key('ArrowRight');
	assert.equal(el.find((e) => e.tag === 'input').length, 0, 'our pick too: no reason is asked');
	key('ArrowRight');
	// the disagreement: one optional line, holding the reason that stands
	assert.equal(el.all('why2')[0].text, 'Why?Save');
	assert.equal(field('reason:4').attrs.placeholder, 'Why? (optional)');
	assert.equal(field('reason:4').attrs.value, 'Ice Beam for the freeze: Surf does not KO either');
	assert.equal(field('reason:4').attrs.maxlength, 500);
	said.length = 0;
	// typed, then Enter: saved as typed, as a note on that request
	field('reason:4').on.input({ target: { value: ' I wanted the freeze, not the damage ' } });
	const enter = key('Enter', { tagName: 'INPUT', dataset: { note: 'reason:4' } });
	assert.equal(enter.prevented, 1);
	assert.deepEqual(plain(said), [['note', { n: said[0][1].n, game: fixture.game, on: 'decision', rqid: 4, turn: 2, text: ' I wanted the freeze, not the damage ', why: 'reason' }]]);
	assert.equal(el.find((e) => e.attrs['data-said'])[0].text, 'Saving…');
	p.noted({ n: said[0][1].n, ok: true });
	assert.equal(el.find((e) => e.attrs['data-said'])[0].text, 'Saved.');
	assert.equal(field('reason:4').attrs.value, ' I wanted the freeze, not the damage ', 'the last one counts');
	// emptied: it is taken back (an empty note); nothing is sent when nothing changed
	field('reason:4').on.input({ target: { value: '   ' } });
	el.find((e) => e.attrs['data-save'] === 'reason:4')[0].on.click();
	assert.deepEqual(plain(said[1][1]), { n: said[1][1].n, game: fixture.game, on: 'decision', rqid: 4, turn: 2, text: '', why: 'reason' });
	p.noted({ n: said[1][1].n, ok: true });
	assert.equal(el.find((e) => e.attrs['data-said'])[0].text, 'Taken back.');
	el.find((e) => e.attrs['data-save'] === 'reason:4')[0].on.click();
	assert.equal(said.length, 2);
	// a save that failed says so, and the words stay in the field
	field('reason:4').on.input({ target: { value: 'again' } });
	el.find((e) => e.attrs['data-save'] === 'reason:4')[0].on.click();
	p.noted({ n: said[2][1].n, ok: false, why: 'It could not be saved: this browser no longer holds what it needs of this game, or saving is off.' });
	assert.match(el.find((e) => e.attrs['data-said'])[0].text, /^It could not be saved/);
	assert.equal(field('reason:4').attrs.value, 'again');
	// the box's question, at the choice it names (not seen: no reason is asked there, the question is)
	data('data-waiting');
	p.lookGo(4);
	assert.equal(data('data-ask')[0].text, 'A question from the box about this choice: Why did you stay in on turn 4?');
	assert.equal(el.find((e) => e.tag === 'input').length, 1);
	field('answer:9').on.input({ target: { value: 'The doorbell rang' } });
	el.find((e) => e.attrs['data-save'] === 'answer:9')[0].on.click();
	assert.deepEqual(plain(said.at(-1)[1]), { n: said.at(-1)[1].n, game: fixture.game, on: 'decision', rqid: 9, turn: 4, text: 'The doorbell rang', why: 'answer', asked: { id: ASK.id, text: ASK.text } });
	p.noted({ n: said.at(-1)[1].n, ok: true });
	p.lookGo(-1);
	assert.equal(data('data-waiting')[0].text, 'You answered the box\'s question: Turn 4 (choice 5 of 6).');
	// with no question in the game's data nothing about one is drawn; where a note cannot be saved there is no field
	const plainGame = lookPanel();
	assert.equal(plainGame.data('data-waiting').length, 0);
	plainGame.p.lookGo(4);
	assert.equal(plainGame.data('data-ask').length, 0);
	const off = lookPanel({ canNote: false });
	off.p.lookGo(1);
	assert.equal(off.el.find((e) => e.tag === 'input').length, 0);
	assert.match(off.el.all('three')[0].text, /Why\? Ice Beam for the freeze: Surf does not KO either/);
});

test('the first page sets and removes the mark by the same rule as the home panel\'s last game', () => {
	const marked = lookPanel();
	marked.said.length = 0;
	marked.data('data-mark')[0].find((e) => e.tag === 'button')[0].on.click();
	assert.deepEqual(marked.said, [['lastMark', fixture.game, false]]);
	// the store's answer (the home panel's own message) is what the page then says
	marked.p.lastGame({ game: fixture.game, mark: false, end: fixture.lookback.end, endedAt: 1 }, null);
	assert.equal(marked.data('data-mark')[0].text, 'You forfeited it. If you left for an outside reason, mark it inconclusive.');
	marked.data('data-mark')[0].find((e) => e.tag === 'button')[0].on.click();
	assert.deepEqual(marked.said.at(-1), ['lastMark', fixture.game, true]);
	// a win, a loss played out: no offer; an earlier game, or saving off: the mark is said, and cannot be changed here
	const won = fresh();
	won.marks = [];
	won.end = { ...won.end, result: 'win', how: 'normal', by: null };
	const w = lookPanel({ copy: won });
	assert.equal(w.data('data-mark').length, 0);
	assert.match(w.data('data-result')[0].text, /^Won, played to the end\.$/);
	const earlier = lookPanel({ last: false, canMark: false });
	assert.equal(earlier.el.all('band')[0].text, 'Looking back: an earlier game of yoursClose');
	assert.equal(earlier.data('data-mark')[0].text, 'Marked inconclusive: neither a win nor a loss. ');
});

test('the look-back closes by its own button, and by itself when a battle of your own starts; nothing of it is a battle\'s view', () => {
	const a = lookPanel();
	assert.equal(a.p.views.size, 0, 'the look-back is never among the views the buttons layer is drawn from');
	a.key('ArrowRight');
	assert.equal(a.p.views.size, 0);
	a.said.length = 0;
	a.nav('close').on.click();
	assert.equal(a.p.lb, null);
	assert.deepEqual(plain(a.said), [['picture', { t: 'unwatch', room: 'battle-gen3ou-77' }]], 'Showdown\'s picture is no longer watched');
	// a battle that is only watched, or the finished game's own view, leaves it open; a battle being played closes it
	const b = lookPanel();
	b.p.view({ room: 'battle-gen3ou-77', status: 'ended', mine: false });
	b.p.view({ room: 'battle-gen3ou-90', status: 'watching', mine: false });
	assert.ok(b.p.lb);
	b.p.view({ room: 'battle-gen3ou-91', status: 'reading', mine: true });
	assert.equal(b.p.lb, null);
	assert.equal(b.p.drawnWithout, true, 'the panel is the battle\'s again');
	// and while one is being played it does not open, nor is it offered after another game
	b.said.length = 0;
	assert.equal(b.p.openLook({ game: fixture.game }), false);
	assert.deepEqual(b.said, []);
	const ended = { room: 'battle-gen3ou-77', status: 'ended', reason: 'Them won.', end: { how: 'normal', by: null }, canMark: true, inconclusive: false, markNote: null, mine: false, game: fixture.game, tally: { turns: 0 } };
	assert.equal(b.p.afterGame(ended), null);
	b.p.views.clear();
	assert.equal(b.p.afterGame(ended).text, 'Look back at this game', 'after a game of yours that was saved: offered quietly');
	assert.equal(b.p.afterGame({ ...ended, game: null }), null);
});

test('Showdown\'s picture: the read-back is said in words at every step; the panel follows the person\'s own use of its controls', () => {
	const { p, el, said, key } = lookPanel();
	const line = () => el.all('picl')[0]?.text ?? null;
	const asked = () => said.findLast(([name, m]) => name === 'picture' && m.n !== undefined)[1];
	const at = () => el.all('at')[0].text;
	// on opening: where the picture is (read only); on the first page nothing is claimed
	assert.equal(asked().t, 'where');
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: true, turn: 5, atStart: false, paused: true, atEnd: true, moving: false, last: 5 });
	assert.equal(line(), null);
	// a step: asked to go to the step's turn, and the read-back said
	key('ArrowRight');
	assert.deepEqual(plain(asked()), { t: 'goto', n: asked().n, room: 'battle-gen3ou-77', turn: 1 });
	assert.equal(line(), null, 'nothing is claimed before the picture has answered');
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: true, turn: 1, paused: true });
	assert.equal(line(), 'Showdown\'s picture shows the start of turn 1.');
	// an answer to an older question is not this step's
	key('ArrowRight');
	p.pictureAt({ t: 'at', n: asked().n - 1, room: 'battle-gen3ou-77', ok: true, turn: 1, paused: true });
	assert.equal(line(), null);
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: true, turn: 2, paused: true });
	// the replacement inside turn 2: the picture shows the start of that turn, and the panel says so
	key('ArrowRight');
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: true, turn: 2, paused: true });
	assert.equal(line(), 'Showdown\'s picture shows the start of turn 2; this choice came after Pert fainted.');
	// the picture's own word that it moved to where it was put changes nothing
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 2, atStart: true, paused: true, atEnd: false, moving: false, last: 5 });
	assert.equal(at(), 'Turn 2 (choice 3 of 6)');
	// THE PERSON USES SHOWDOWN'S OWN CONTROLS: the panel goes to the first choice of that turn, and does not move the picture in answer
	const before = said.length;
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 4, atStart: true, paused: true, atEnd: false, moving: false, last: 5 });
	assert.equal(at(), 'Turn 4 (choice 5 of 6)');
	assert.equal(line(), 'Showdown\'s picture shows the start of turn 4.');
	// played on: inside the turn the panel stays; at the next turn it follows, turn by turn
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 4, atStart: false, paused: false, atEnd: false, moving: false, last: 5 });
	assert.deepEqual([at(), line()], ['Turn 4 (choice 5 of 6)', 'Showdown\'s picture is playing turn 4.']);
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 5, atStart: false, paused: false, atEnd: false, moving: false, last: 5 });
	assert.deepEqual([at(), line()], ['Turn 5 (choice 6 of 6)', 'Showdown\'s picture is playing turn 5.']);
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 2, atStart: true, paused: true, atEnd: false, moving: false, last: 5 });
	assert.equal(at(), 'Turn 2 (choice 2 of 6)', 'the FIRST choice of the turn');
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 0, atStart: false, paused: true, atEnd: false, moving: false, last: 5 });
	assert.equal(at(), 'Summary (6 choices)', 'before turn 1: the first page');
	assert.equal(said.length, before, 'following never moves the picture');
	// a seek that is under way, another room's picture, a question in flight: not followed
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 3, atStart: true, paused: true, moving: true, last: 5 });
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-12', ok: true, turn: 3, atStart: true, paused: true, moving: false, last: 5 });
	assert.equal(at(), 'Summary (6 choices)');
	// the picture did not take a step: the panel says where it is, and keeps the choice the person asked for
	p.lookGo(3);
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: false, why: 'the picture is not at the start of that turn', turn: 2, paused: true });
	assert.equal(line(), 'Showdown\'s picture is at turn 2, not turn 3: the picture is not at the start of that turn.');
	p.pictureMoved({ t: 'moved', room: 'battle-gen3ou-77', ok: true, turn: 2, atStart: false, paused: true, atEnd: false, moving: false, last: 5 });
	assert.deepEqual([at(), line()], ['Turn 3 (choice 4 of 6)', 'Showdown\'s picture is at turn 2.']);
	// the battle's room is closed: the panel carries on alone, and says so
	p.lookGo(4);
	p.pictureAt({ t: 'at', n: asked().n, room: 'battle-gen3ou-77', ok: false, why: 'not available here' });
	assert.deepEqual([at(), line()], ['Turn 4 (choice 5 of 6)', 'Showdown\'s picture of this game is no longer on this page.']);
	// no answer at all in time
	p.lookGo(5);
	p.lb.asked.at -= 5000;
	p.lb.late = p.lookOverdue();
	p.draw();
	assert.equal(line(), 'Showdown\'s picture was not moved: the page did not answer.');
});

test('with no battle of the game on the page the look-back works alone and says so; a room that holds another game is not moved', () => {
	const alone = lookPanel({ room: null });
	assert.equal(alone.el.all('picl')[0].text, 'This look-back works alone: the battle of this game is not open on this page, so Showdown\'s picture is not moved.');
	alone.key('ArrowRight');
	alone.key('ArrowRight');
	assert.deepEqual(alone.said.map(([name]) => name), ['look'], 'nothing is asked of the picture');
	assert.equal(alone.el.all('picl')[0].text, 'This look-back works alone: the battle of this game is not open on this page, so Showdown\'s picture is not moved.');
	// the room on the page holds a battle with another number of turns: it is not this game's, and is left alone
	const other = lookPanel();
	const where = other.said.findLast(([name, m]) => name === 'picture' && m.t === 'where')[1];
	other.p.pictureAt({ t: 'at', n: where.n, room: 'battle-gen3ou-77', ok: true, turn: 9, atStart: false, paused: true, atEnd: true, moving: false, last: 9 });
	assert.equal(other.p.lb.room, null);
	other.said.length = 0;
	other.key('ArrowRight');
	assert.deepEqual(other.said, []);
});

test('a game with no copy to draw says why in plain words: never an error, never a wait that stays', () => {
	const open = (answer) => {
		const x = lookPanel();
		x.p.closeLook();
		x.said.length = 0;
		x.p.openLook({ game: fixture.game });
		assert.equal(x.el.all('msg')[0].text, 'Opening this game…');
		if (answer) x.p.look({ n: x.said[0][1].n, game: fixture.game, copy: null, ...answer });
		return x;
	};
	const words = (why) => open({ why }).el.all('msg')[0].text;
	assert.equal(words('old-box'), 'This game is on the box; looking back at it is available after the box\'s service is updated.');
	assert.equal(words('no-game'), 'This game is no longer kept in this browser, and the box does not hold it.');
	assert.equal(words('box-away'), 'This game is no longer kept in this browser, and the box does not answer right now. Try again when it does.');
	assert.equal(words('no-box'), 'This game is no longer kept in this browser, and no box is set up to read it from.');
	assert.equal(words('something new'), 'There is no finished game to look back at.');
	// a copy that is not one (the box's answer is looked at before it is drawn) is not drawn
	const odd = open(null);
	odd.p.look({ n: odd.said[0][1].n, game: fixture.game, copy: { v: 1, steps: 'many' } });
	assert.equal(odd.el.all('msg')[0].text, 'There is no finished game to look back at.');
	assert.deepEqual(odd.el.all('band')[0].text, 'Looking backClose');
	// no answer from the add-on: said, after a while, with the way out
	const silent = open(null);
	silent.p.lb.since -= 13000;
	assert.equal(silent.p.lookOverdue(), true);
	silent.p.mount = () => {};
	silent.p.watchRoom = () => {};
	silent.p.layout = () => ({ cols: 1, width: 350, left: 0, top: 56 });
	silent.p.shownRooms = () => [];
	silent.p.shadow = {};
	silent.page.innerHeight = 900;
	silent.p.drawLook();
	assert.equal(silent.el.all('msg')[0].text, 'The add-on does not answer: reload this page.');
	// an answer to an opening that was closed meanwhile is not drawn
	const late = open(null);
	const n = late.said[0][1].n;
	late.p.closeLook();
	late.p.look({ n, game: fixture.game, copy: fresh() });
	assert.equal(late.p.lb, null);
});
