// The advice as it is shown (`extension/advice.js`): the network's rows with what the rules say about each. What must
// hold whatever the position: the network's percentages are never changed, an option that cannot happen is taken out
// with its share stated, one that probably cannot is marked and stands below the ones that can.
import assert from 'node:assert/strict';
import test from 'node:test';
import { AGAINST_PEOPLE, againstPeople, annotate, deadOn } from '../extension/advice.js';

const N = globalThis.Gen3Numbers;
const mv = (id, o = {}) => ({ id, name: id, kind: 'damage', pct: [20, 25], ko: { one: 0, two: 0 }, ...o });
const status = (id, effect, o = {}) => ({ id, name: id, kind: 'status', effect, ...o });
const pick = () => [
	{ kind: 'switch', token: 'switch Blissey', label: 'Switch to Blissey', nick: 'Blissey', id: null, p: 0.5 },
	{ kind: 'move', token: 'move protect', label: 'Protect', id: 'protect', p: 0.3 },
	{ kind: 'move', token: 'move toxic', label: 'Toxic', id: 'toxic', p: 0.15 },
	{ kind: 'switch', token: 'switch Zangoose', label: 'Switch to Zangoose', nick: 'Zangoose', id: null, p: 0.05 }];
const intent = () => [
	{ kind: 'move', id: 'thunderbolt', label: 'Thunderbolt', seen: true, p: 0.6 }, { kind: 'switch', id: 'snorlax', label: 'Switch to Snorlax', seen: true, p: 0.25 },
	{ kind: 'move', id: 'calmmind', label: 'Calm Mind', seen: true, p: 0.1 }, { kind: 'other_species', id: '', label: 'Switch to another unseen one', seen: false, p: 0.05 }];
const calc = (o = {}) => ({
	out: [{ to: 'magneton', active: true, moves: [status('protect', undefined, { chance: 0.5 }), status('toxic', { does: 'badly poisons', fails: 'Poison and Steel types cannot be poisoned' }, { range: { pct: [0, 0], ko_one: [0, 0], sets: 12, no_damage: 12, fails: 12 } })] },
		{ to: 'snorlax', active: false, moves: [status('protect', undefined, { chance: 0.5 }), status('toxic', { does: 'badly poisons', fails: null })] }],
	in: [{ to: 'p1: Skarmory', active: true, moves: [mv('thunderbolt'), status('calmmind', undefined)] }],
	trap: { ours: null, theirs: null }, protect: { ours: { n: 1, chance: 0.5 }, theirs: { n: 0, chance: 1 } }, ...o });
const sum = (rows) => rows.reduce((s, r) => s + r.p, 0);

test('with no numbers the rows are the network\'s own, untouched', () => {
	for (const c of [null, { error: 'no numbers' }]) {
		const a = annotate({ pick: pick(), intent: intent(), calc: c });
		assert.deepEqual(a, { pick: pick(), intent: intent(), ours: null, theirs: null });
	}
	assert.deepEqual(annotate({ pick: null, intent: null, calc: calc() }), { pick: null, intent: null, ours: null, theirs: null });
});

test('a switch their ability probably stops is marked and listed below what can happen; no percentage changes', () => {
	const a = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: { verdict: 'likely', p: 0.9992, by: 'Magnet Pull', request: 'maybe' }, theirs: null } }) });
	assert.deepEqual(a.pick.map((r) => r.token), ['move protect', 'move toxic', 'switch Blissey', 'switch Zangoose']);
	assert.deepEqual(a.pick.map((r) => r.p), [0.3, 0.15, 0.5, 0.05], 'the network\'s own figures');
	assert.equal(sum(a.pick), 1);
	assert.deepEqual(a.pick[2].mark, { kind: 'trapped', verdict: 'likely', by: 'Magnet Pull', p: 0.9992 });
	assert.ok(a.pick[2].unsure && a.pick[3].unsure);
	assert.deepEqual(a.ours, { verdict: 'likely', p: 0.9992, by: 'Magnet Pull', request: 'maybe', removed: 0, marked: 0.55 });
	// the marked switches may be folded below the moves in a short window: the sentence says what the network gave them
	assert.equal(N.held(a.ours, 'ours', 'Magneton'), 'You are likely held in by Magneton\'s Magnet Pull (>99% of Magneton have it, by Smogon\'s usage): a switch would then be refused. The network gave switches 55%.');
	assert.equal(N.heldBrief(a.ours, 'ours', 'Magneton'), 'You are likely trapped: Magnet Pull (>99% of Magneton). The network gave switches 55%.');
	// only possible (under a half): marked, and left where the network put it
	const b = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: { verdict: 'possible', p: 0.12, by: 'Arena Trap', request: 'maybe' }, theirs: null } }) });
	assert.deepEqual(b.pick.map((r) => r.token), pick().map((r) => r.token));
	assert.equal(N.mark(b.pick[0].mark, 'Trapinch'), 'may be trapped: Arena Trap (12% of Trapinch)');
	assert.equal(N.mark({ kind: 'trapped', verdict: 'possible', by: 'Magnet Pull', p: null }, 'Nosepass'), 'may be trapped: Magnet Pull');
});

test('a certain trap takes the switches out, says what share the network gave them, and leaves every other figure as it was', () => {
	const a = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: { verdict: 'certain', p: null, by: 'Magnet Pull', request: 'maybe' }, theirs: null } }) });
	assert.deepEqual(a.pick.map((r) => [r.token, r.p]), [['move protect', 0.3], ['move toxic', 0.15]]);
	assert.ok(Math.abs(a.ours.removed - 0.55) < 1e-12);
	assert.ok(Math.abs(sum(a.pick) + a.ours.removed - 1) < 1e-12, 'what was taken out is accounted for, not spread over the rest');
	assert.match(N.held(a.ours, 'ours', 'Magneton'), /^You cannot switch: held in by Magneton's Magnet Pull\. The network gave switches 55%; its other figures are shown unchanged\.$/);
	// their side: our own trap on them takes their switches out the same way
	const t = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: null, theirs: { verdict: 'certain', p: null, by: 'Arena Trap', request: null } } }) });
	assert.deepEqual(t.intent.map((r) => [r.id, r.p]), [['thunderbolt', 0.6], ['calmmind', 0.1]]);
	assert.ok(Math.abs(t.theirs.removed - 0.3) < 1e-12);
	assert.equal(N.held(t.theirs, 'theirs', 'Dugtrio'), 'They cannot switch: held in by your Arena Trap. The network gave a switch 30%; its other figures are shown unchanged.');
	assert.equal(N.held({ verdict: 'certain', by: 'Mean Look, Block or Spider Web', removed: 0 }, 'ours', 'Umbreon'), 'You cannot switch: held in by Mean Look, Block or Spider Web.');
	assert.equal(N.held(null, 'ours', 'x'), '');
});

test('a move that cannot be chosen this turn is marked on either side, with the network\'s figure; a probable lock says its share', () => {
	const c = calc();
	c.in[0].moves[1].cannot = { why: 'Taunt', p: 1 };
	c.out[0].moves[1].cannot = { why: 'Imprison', p: 1 };
	const a = annotate({ pick: pick(), intent: intent(), calc: c });
	assert.deepEqual(a.intent.map((r) => r.id || r.kind), ['thunderbolt', 'snorlax', 'other_species', 'calmmind'], 'below what can happen');
	assert.equal(a.intent.at(-1).p, 0.1);
	assert.equal(N.mark(a.intent.at(-1).mark), 'cannot be used: Taunt');
	assert.equal(N.mark(a.pick.at(-1).mark), 'cannot be used: Imprison');
	assert.equal(a.pick.at(-1).token, 'move toxic');
	assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: 0.9583 }), 'likely locked out: Choice Band (96%)');
	assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: 0.2 }), 'may be locked out: Choice Band (20%)');
});

test('a pick that does nothing to their active Pokemon says so, and what it does to the one they are expected to bring in', () => {
	const a = annotate({ pick: pick(), intent: intent(), calc: calc() });
	const toxic = a.pick.find((r) => r.id === 'toxic');
	assert.deepEqual(toxic.dead, { why: 'Poison and Steel types cannot be poisoned', fails: 12, sets: 12, all: true });
	assert.deepEqual(toxic.swap, { id: 'snorlax', to: 'Snorlax', p: 0.25, total: 0.3 });
	assert.ok(toxic.unsure);
	const c = calc();
	assert.equal(N.purpose(toxic, c.out[0].moves[1], c.out[1].moves[1], 'Magneton'), 'fails on Magneton (Poison and Steel types cannot be poisoned); badly poisons Snorlax if they switch to it (25%)');
	// a pick that works says nothing of a switch nobody expects ...
	const protect = a.pick.find((r) => r.id === 'protect');
	assert.equal(protect.swap, undefined);
	assert.equal(protect.chance, 0.5);
	// ... and names it when the network expects one (a half or more)
	const sw = intent().map((r) => (r.id === 'snorlax' ? { ...r, p: 0.7 } : r.id === 'thunderbolt' ? { ...r, p: 0.15 } : r));
	assert.deepEqual(annotate({ pick: pick(), intent: sw, calc: calc() }).pick.find((r) => r.id === 'protect').swap, { id: 'snorlax', to: 'Snorlax', p: 0.7, total: 0.75 });
	// works on some likely sets only: said as that, never as "fails"
	assert.deepEqual(deadOn(status('thunderwave', { does: 'paralyses', fails: null }, { range: { sets: 12, fails: 3 } })), { why: null, fails: 3, sets: 12, all: false });
	assert.equal(N.purpose({ dead: { why: null, fails: 3, sets: 12, all: false } }, status('thunderwave', { does: 'paralyses', fails: null }), null, 'Jolteon'), 'fails on 3 of Jolteon\'s 12 likely sets');
	assert.equal(deadOn(mv('surf')), null);
	assert.deepEqual(deadOn({ kind: 'immune', why: 'its type' }), { why: 'its type', fails: 1, sets: 1, all: true });
	assert.equal(N.purpose({ dead: { why: 'its type', fails: 1, sets: 1, all: true } }, { kind: 'immune', why: 'its type' }, null, 'Gengar'), 'no effect on Gengar (its type)');
});

// Measured: against people the network is surer than it is right. The note says so in plain words; no figure is rescaled.
test('against a person, a call the network is 90% or more sure of says how often such calls came true', () => {
	// the figures, and only these (the model blind-spots hand-over of 2026-12-25, section 5)
	assert.deepEqual(AGAINST_PEOPLE, { switch: [{ from: 0.9, to: Infinity, right: 100 * 22 / 31, n: 31 }], move: [{ from: 0.9, to: 0.95, right: 77.1, n: 218 }, { from: 0.95, to: Infinity, right: 88.5, n: 61 }] });
	assert.equal(N.people(againstPeople('switch', 0.93)), 'against people, calls this sure came true about 7 in 10');
	assert.equal(N.people(againstPeople('switch', 0.99)), 'against people, calls this sure came true about 7 in 10');
	assert.equal(N.people(againstPeople('move', 0.92)), 'against people, calls this sure came true about 3 in 4');
	assert.equal(N.people(againstPeople('move', 0.97)), 'against people, calls this sure came true about 9 in 10');
	assert.equal(againstPeople('move', 0.899), null);
	assert.equal(againstPeople('other_move', 0.99), null);
	assert.match(N.peopleFull(againstPeople('switch', 0.93)), /the person did it 71% of 31 times.*unchanged/);
	const sure = intent().map((r) => (r.id === 'snorlax' ? { ...r, p: 0.93 } : { ...r, p: r.p / 10 }));
	// against a person: the first expected action carries the note, and so does a pick that rests on that switch
	let a = annotate({ pick: pick(), intent: sure, calc: calc(), people: true });
	assert.deepEqual(a.intent.map((r) => [r.id, r.p, r.people ?? null]), sure.sort((x, y) => 0).map((r) => [r.id, r.p, r.id === 'snorlax' ? { kind: 'switch', right: 100 * 22 / 31, n: 31 } : null]));
	const toxic = a.pick.find((r) => r.id === 'toxic');
	assert.deepEqual(toxic.swap.people, { kind: 'switch', right: 100 * 22 / 31, n: 31 });
	const c = calc();
	assert.equal(N.purpose(toxic, c.out[0].moves[1], c.out[1].moves[1], 'Magneton'),
		'fails on Magneton (Poison and Steel types cannot be poisoned); badly poisons Snorlax if they switch to it (93%); against people, calls this sure came true about 7 in 10');
	// against one of our own bots (the demo, our own server): no note; and never on a catch-all row or below 90%
	a = annotate({ pick: pick(), intent: sure, calc: calc(), people: false });
	assert.ok(a.intent.every((r) => !r.people) && !a.pick.find((r) => r.id === 'toxic').swap.people);
	a = annotate({ pick: pick(), intent: intent(), calc: calc(), people: true });
	assert.ok(a.intent.every((r) => !r.people));
	a = annotate({ pick: pick(), intent: [{ kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.95 }, { kind: 'move', id: 'thunderbolt', label: 'Thunderbolt', seen: true, p: 0.05 }], calc: calc(), people: true });
	assert.ok(a.intent.every((r) => !r.people));
});
