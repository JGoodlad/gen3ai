// The advice as it is shown (`extension/advice.js`): the network's rows with what the rules say about each. What must
// hold whatever the position: the network's percentages are never changed, an option that cannot happen is taken out
// with its share stated, one that probably cannot is marked and stands below the ones that can.
import assert from 'node:assert/strict';
import test from 'node:test';
import { AGAINST_PEOPLE, againstPeople, annotate, backOf, deadOn, EXPLODES, explodes, MAY_RETURN } from '../extension/advice.js';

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
		assert.deepEqual(a, { pick: pick(), intent: intent(), ours: null, theirs: null, usual: null });
	}
	assert.deepEqual(annotate({ pick: null, intent: null, calc: calc() }), { pick: null, intent: null, ours: null, theirs: null, usual: null });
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
	// a reason that rests on an item they have not shown is an IF with Smogon's share, never a fact
	assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: 0.9583 }), 'locked out if Choice Band (96%)');
	assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: 0.9583 }, null, true), 'locked out if it holds a Choice Band (96% do)', 'the whole sentence is the tooltip\'s');
	assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: 0.2 }), 'locked out if Choice Band (20%)');
});

// Their Aerodactyl has used Substitute. Most Aerodactyl hold a Choice Band by Smogon's usage, so before 1.3.3 every other
// move of it was "probably locked out" and was moved below the rest: "What they will do" opened with "Any other move",
// and its attacks were under "show more". A demotion must never rest on a guess: the rows are marked with the IF, and
// their order is the network's.
test('their moves that a Choice Band they have NOT shown would lock out are marked and stay in the network\'s order', () => {
	const rows = () => [
		{ kind: 'move', id: 'earthquake', label: 'Earthquake', seen: true, p: 0.34 }, { kind: 'move', id: 'rockslide', label: 'Rock Slide', seen: true, p: 0.28 },
		{ kind: 'move', id: 'doubleedge', label: 'Double-Edge', seen: false, p: 0.21 }, { kind: 'other_move', id: '', label: 'Any other move', seen: false, p: 0.07 },
		{ kind: 'move', id: 'substitute', label: 'Substitute', seen: true, p: 0.04 }, { kind: 'switch', id: 'blissey', label: 'Switch to Blissey', seen: true, p: 0.06 }];
	const band = 0.72;
	const c = calc();
	c.in[0].moves = [mv('earthquake'), mv('rockslide'), mv('doubleedge'), status('substitute', undefined)];
	for (const m of c.in[0].moves.slice(0, 3)) m.cannot = { why: 'Choice Band', p: band };
	const a = annotate({ pick: pick(), intent: rows(), calc: c });
	assert.deepEqual(a.intent.map((r) => r.id || r.kind), ['earthquake', 'rockslide', 'doubleedge', 'other_move', 'substitute', 'blissey'], 'the network\'s own order');
	assert.deepEqual(a.intent.map((r) => r.p), rows().map((r) => r.p), 'and its own figures');
	assert.deepEqual(a.intent.slice(0, 3).map((r) => r.mark), Array(3).fill({ kind: 'cannot', why: 'Choice Band', p: band }));
	assert.equal(N.mark(a.intent[0].mark), 'locked out if Choice Band (72%)');
	// however large the share: a guess is a guess
	for (const m of c.in[0].moves.slice(0, 3)) m.cannot = { why: 'Choice Band', p: 0.999 };
	assert.equal(annotate({ pick: pick(), intent: rows(), calc: c }).intent[0].id, 'earthquake');
	// a Choice Band that WAS shown is a fact: then the locked moves stand below what can be chosen
	for (const m of c.in[0].moves.slice(0, 3)) m.cannot = { why: 'Choice Band', p: 1 };
	assert.deepEqual(annotate({ pick: pick(), intent: rows(), calc: c }).intent.map((r) => r.id || r.kind), ['other_move', 'substitute', 'blissey', 'earthquake', 'rockslide', 'doubleedge']);
});

test('their switches that our ability probably stops are marked and stay in the network\'s order; only ours stand below', () => {
	const likely = { verdict: 'likely', p: 0.8, by: 'Arena Trap', request: null };
	const a = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: null, theirs: likely } }) });
	assert.deepEqual(a.intent.map((r) => r.id || r.kind), ['thunderbolt', 'snorlax', 'calmmind', 'other_species'], 'the network\'s own order');
	assert.equal(a.intent[1].mark.kind, 'trapped');
	assert.equal(a.intent[3].mark.kind, 'trapped');
	assert.deepEqual(a.intent.map((r) => r.p), intent().map((r) => r.p));
	// ours, as asked for: a switch their ability probably stops stands below what can happen
	const b = annotate({ pick: pick(), intent: intent(), calc: calc({ trap: { ours: { ...likely, by: 'Magnet Pull', request: 'maybe' }, theirs: null } }) });
	assert.deepEqual(b.pick.map((r) => r.token), ['move protect', 'move toxic', 'switch Blissey', 'switch Zangoose']);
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
	// the figures, and only these (designs/research_state/measurements/assist_forecast_2026-12-30/calls.json)
	assert.deepEqual(AGAINST_PEOPLE, { switch: [{ from: 0.9, to: Infinity, right: 70.9, n: 261 }], move: [{ from: 0.9, to: Infinity, right: 74.4, n: 1852 }] });
	assert.equal(N.people(againstPeople('switch', 0.93)), 'against people, calls this sure came true about 7 in 10');
	assert.equal(N.people(againstPeople('switch', 0.99)), 'against people, calls this sure came true about 7 in 10');
	assert.equal(N.people(againstPeople('move', 0.92)), 'against people, calls this sure came true about 3 in 4');
	assert.equal(N.people(againstPeople('move', 0.97)), 'against people, calls this sure came true about 3 in 4');
	assert.equal(againstPeople('move', 0.899), null);
	assert.equal(againstPeople('other_move', 0.99), null);
	assert.match(N.peopleFull(againstPeople('switch', 0.93)), /the person did it 70\.9% of 261 times.*unchanged/);
	const sure = intent().map((r) => (r.id === 'snorlax' ? { ...r, p: 0.93 } : { ...r, p: r.p / 10 }));
	// against a person: the first expected action carries the note, and so does a pick that rests on that switch
	let a = annotate({ pick: pick(), intent: sure, calc: calc(), people: true });
	assert.deepEqual(a.intent.map((r) => [r.id, r.p, r.people ?? null]), sure.sort((x, y) => 0).map((r) => [r.id, r.p, r.id === 'snorlax' ? { kind: 'switch', right: 70.9, n: 261 } : null]));
	const toxic = a.pick.find((r) => r.id === 'toxic');
	assert.deepEqual(toxic.swap.people, { kind: 'switch', right: 70.9, n: 261 });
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

// Under a move of ours that gives a status: their active Pokemon can lift it again. What would lift it is the
// simulator's rule (`m.cures`, from `rules.rs` `cured_by`); whether they have it is what they showed, their ability as the
// position knows it, or the network's belief, said with its own figure.
test('a status move of ours says when their active Pokemon can cure the status, and how sure that is', () => {
	const cures = ['refresh', 'rest', 'naturalcure'];
	const position = (o = {}, them = {}) => calc({
		out: [{ to: 'swampert', active: true, moves: [status('protect', undefined), status('toxic', { does: 'badly poisons', fails: null }, { cures, ...o }), mv('surf')] }],
		them: [{ id: 'swampert', species: 'Swampert', active: true, fainted: false, ability: { id: 'torrent', name: 'Torrent', src: 'assumed' }, ...them }] });
	const card = (seen = [], guesses = []) => [{ id: 'swampert', species: 'Swampert', active: true, fainted: false, seen: seen.map((id) => ({ id, name: id })), guesses }];
	const rows = () => [{ kind: 'move', token: 'move toxic', label: 'Toxic', id: 'toxic', p: 0.7 }, { kind: 'move', token: 'move surf', label: 'Surf', id: 'surf', p: 0.2 }, { kind: 'move', token: 'move protect', label: 'Protect', id: 'protect', p: 0.1 }];
	const toxic = (c, mons) => annotate({ pick: rows(), intent: intent(), calc: c, mons }).pick.find((r) => r.id === 'toxic');
	const line = (c, mons) => { const r = toxic(c, mons); return r.cure ? N.cure(r.cure) : null; };

	// shown Refresh under Toxic, and shown Rest
	assert.deepEqual(toxic(position(), card(['earthquake', 'refresh'])).cure, { by: 'refresh', sure: true, p: 1 });
	assert.equal(line(position(), card(['earthquake', 'refresh'])), 'they have shown Refresh and can cure it');
	assert.equal(line(position(), card(['rest'])), 'they have shown Rest and can sleep it off');
	// a Natural Cure that was shown, and one that is certain because its species can have no other ability: the
	// position says `sure` for both (`board.rs`; the recorded case `cure` holds the second against the real reading)
	assert.equal(line(position({}, { ability: { id: 'naturalcure', name: 'Natural Cure', src: 'known' }, natural_cure: { sure: true, p: 1 } }), card()), 'Natural Cure: cured when it switches out');
	assert.deepEqual(toxic(position({}, { natural_cure: { sure: true, p: 1 } }), card()).cure, { by: 'naturalcure', sure: true, p: 1 });
	// only likely: said with the figure that was given, from 20% up; never below, and never when the same move was shown
	const guess = (id, p) => [{ id, name: id, p }];
	assert.deepEqual(toxic(position(), card([], guess('refresh', 0.23))).cure, { by: 'refresh', sure: false, p: 0.23 });
	assert.equal(line(position(), card([], guess('refresh', 0.23))), 'may have Refresh (23%)');
	assert.equal(line(position(), card([], guess('refresh', 0.19))), null);
	assert.equal(line(position(), card([], guess('rest', 0.2))), 'may have Rest (20%)');
	// (Smogon's share of an ability names whose it is; the network's belief in a move stands alone)
	assert.match(line(position({}, { natural_cure: { sure: false, p: 0.61 } }), card()), /^may have Natural Cure \(61% of [A-Z][a-z]+\)$/);
	assert.equal(line(position({}, { natural_cure: { sure: false, p: 0.19 } }), card()), null);
	assert.equal(line(position(), card(['refresh'], guess('refresh', 0.23))), 'they have shown Refresh and can cure it');
	// one line: what is certain before what is likely, then the likelier
	assert.equal(line(position({}, { natural_cure: { sure: false, p: 0.9 } }), card(['rest'], guess('refresh', 0.5))), 'they have shown Rest and can sleep it off');
	assert.equal(line(position({}, { natural_cure: { sure: false, p: 0.3 } }), card([], guess('refresh', 0.5))), 'may have Refresh (50%)');
	// only what the simulator says lifts THIS status: a sleep move is not cured by Refresh or Rest
	assert.equal(line(position({ cures: ['naturalcure'] }), card(['refresh', 'rest'])), null);
	assert.equal(line(position({ cures: undefined }), card(['refresh'])), null);
	// no line when the move does nothing to them anyway: the "fails on" line says more
	const dead = position({ effect: { does: 'badly poisons', fails: 'already paralysed' } });
	assert.equal(toxic(dead, card(['refresh'])).cure, undefined);
	assert.equal(toxic(dead, card(['refresh'])).dead.why, 'already paralysed');
	// no line for a damaging move, nor for a move aimed at ourselves; with no card and no numbers nothing is claimed
	const a = annotate({ pick: rows(), intent: intent(), calc: position(), mons: card(['refresh', 'rest']) });
	assert.deepEqual(a.pick.map((r) => [r.id, !!r.cure]), [['toxic', true], ['surf', false], ['protect', false]]);
	assert.equal(toxic(position(), []).cure, undefined);
	// the network's figures are as they were: every row's own, and the belief said beside the cure
	assert.deepEqual(a.pick.map((r) => r.p), rows().map((r) => r.p));
	assert.deepEqual(a.intent.map((r) => r.p), intent().map((r) => r.p));
	assert.equal(N.cure({ by: 'refresh', sure: false, p: 0.23 }), 'may have Refresh (23%)');
});

// THE COUNTER / MIRROR COAT LINE. Which of the two turns a move of ours back is the
// simulator's rule (`m.back`, from `rules.rs` `returned_by`: by the move's gen 3 category, Hidden Power, a Ghost's and
// a Dark type's immunity, a Substitute); whether they have it is what they showed, or the network's own belief.
test('a damaging move of ours says when their active Pokemon has shown, or may have, the move that turns it back', () => {
	const position = (moves) => calc({ out: [{ to: 'swampert', active: true, moves }],
		them: [{ id: 'swampert', species: 'Swampert', active: true, fainted: false, ability: { id: 'torrent', name: 'Torrent', src: 'assumed' } }] });
	const card = (seen = [], guesses = []) => [{ id: 'swampert', species: 'Swampert', active: true, fainted: false, seen: seen.map((id) => ({ id, name: id })), guesses }];
	const guess = (...g) => g.map(([id, p]) => ({ id, name: id, p }));
	const rows = (ids) => ids.map((id, i) => ({ kind: 'move', token: `move ${id}`, label: id, id, p: [0.6, 0.3, 0.1][i] }));
	const said = (moves, mons) => annotate({ pick: rows(moves.map((m) => m.id)), intent: intent(), calc: position(moves), mons }).pick.map((r) => (r.back ? N.back(r.back) : null));
	const eq = mv('earthquake', { back: 'counter' });
	const surf = mv('surf', { back: 'mirrorcoat' });

	// shown Counter under a physical move, and nothing under the special one beside it; the other way round for Mirror Coat
	assert.deepEqual(said([eq, surf], card(['counter'])), ['they have shown Counter', null]);
	assert.deepEqual(said([eq, surf], card(['mirrorcoat'])), [null, 'they have shown Mirror Coat']);
	assert.deepEqual(said([eq, surf], card(['counter', 'mirrorcoat'])), ['they have shown Counter', 'they have shown Mirror Coat']);
	// not shown: the network's own belief, with its figure, from 10% up and never below
	assert.equal(MAY_RETURN, 0.1);
	assert.deepEqual(said([eq, surf], card([], guess(['counter', 0.23], ['mirrorcoat', 0.12]))), ['may have Counter (23%)', 'may have Mirror Coat (12%)']);
	assert.deepEqual(said([eq, surf], card([], guess(['counter', 0.1], ['mirrorcoat', 0.09]))), ['may have Counter (10%)', null]);
	assert.deepEqual(backOf('counter', card([], guess(['counter', 0.23]))[0]), { by: 'counter', sure: false, p: 0.23 });
	assert.deepEqual(backOf('counter', card(['counter'], guess(['counter', 0.23]))[0]), { by: 'counter', sure: true, p: 1 }, 'shown counts, whatever the guess says');
	// only what the simulator says returns THIS move: a move it names nothing for gets no line (a status move, a move
	// into a Substitute, Shadow Ball from our Gengar), whatever they have shown
	assert.deepEqual(said([mv('shadowball'), status('toxic', { does: 'badly poisons', fails: null })], card(['counter', 'mirrorcoat'])), [null, null]);
	// a Hidden Power the simulator gives to Counter is Counter's, special type or not: the line follows `back`, not a category
	assert.deepEqual(said([mv('hiddenpowerice', { back: 'counter', cat: 'Special' })], card(['counter', 'mirrorcoat'])), ['they have shown Counter']);
	// no line when the move does nothing to them (immune), and none when it is a KO whatever set they have
	assert.deepEqual(said([{ id: 'earthquake', name: 'earthquake', kind: 'immune', why: 'Levitate', back: 'counter' }], card(['counter'])), [null]);
	assert.deepEqual(said([mv('earthquake', { back: 'counter', ko: { one: 1, two: 1 } })], card(['counter'])), [null]);
	assert.deepEqual(said([mv('earthquake', { back: 'counter', ko: { one: 1, two: 1 }, range: { pct: [80, 130], ko_one: [0.4, 1], sets: 12, no_damage: 0, fails: 0 } })], card(['counter'])),
		['they have shown Counter'], 'a KO on the set shown, not on every likely one: it may live to answer');
	assert.deepEqual(said([mv('earthquake', { back: 'counter', range: { pct: [110, 130], ko_one: [1, 1], sets: 12, no_damage: 0, fails: 0 } })], card(['counter'])), [null]);
	// with no card nothing is claimed; and the network's figures are as they were
	assert.deepEqual(said([eq, surf], []), [null, null]);
	const a = annotate({ pick: rows(['earthquake', 'surf']), intent: intent(), calc: position([eq, surf]), mons: card(['counter']) });
	assert.deepEqual(a.pick.map((r) => r.p), [0.6, 0.3]);
	assert.deepEqual(a.intent.map((r) => r.p), intent().map((r) => r.p));
});

// HOW OFTEN STRONG PLAYERS EXPLODE: a base rate beside the move, by the HP of the Pokemon that may have it. It changes nothing
// the network said.
test('their Explosion or Self-Destruct carries how often strong players use it, by HP, and no figure of the network moves', () => {
	const boom = mv('explosion', { src: 'likely' });
	const them = (id, hp_pct) => ({ id, species: id, active: true, fainted: false, hp_pct, ability: { id: 'clearbody', name: 'Clear Body', src: 'assumed' } });
	const at = (hp) => explodes(them('metagross', hp), [boom]);
	// the counts are the measured ones, and the figure is worked out from them
	assert.deepEqual(EXPLODES.byHp.map((b) => [b.uses, b.turns]), [[16647, 238533], [8646, 76142], [4693, 39390]]);
	assert.deepEqual([100, 68, 67, 34, 33, 1].map((hp) => [at(hp).per100, at(hp).hp]), [[7, 'above 67%'], [7, 'above 67%'], [11, 'at 34–67%'], [11, 'at 34–67%'], [12, 'below 34%'], [12, 'below 34%']]);
	// the rarer carriers were counted together: one figure, no HP; a species that was not counted has none
	assert.deepEqual(explodes(them('regice', 20), [boom]), { ids: ['explosion'], hp: null, uses: 4480, turns: 56725, per100: 8 });
	assert.equal(explodes(them('tyranitar', 20), [boom]), null);
	assert.equal(EXPLODES.ten.length + EXPLODES.rest.length, 31);
	assert.equal(EXPLODES.ten.filter((s) => EXPLODES.rest.includes(s)).length, 0);
	// none where it has no such move, or the move can do nothing this turn; both moves share the one rate
	assert.equal(explodes(them('metagross', 100), [mv('earthquake')]), null);
	assert.equal(explodes(them('metagross', 100), [{ id: 'explosion', name: 'Explosion', kind: 'immune', why: 'Ghost' }]), null);
	assert.equal(explodes(them('metagross', 100), [mv('explosion', { cannot: { why: 'Disable', p: 1 } })]), null);
	assert.deepEqual(explodes(them('metagross', 100), [mv('explosion', { cannot: { why: 'Choice Band', p: 0.4 } })]).ids, ['explosion'], 'an "if" is not a fact');
	assert.deepEqual(explodes(them('weezing', 100), [boom, mv('selfdestruct')]).ids, ['explosion', 'selfdestruct']);

	// through `annotate`: beside the rows, which are byte for byte what they are where nothing is said
	const says = (id, rows = intent()) => annotate({ pick: pick(), intent: rows, calc: calc({ them: [them(id, 20)], in: [{ to: 'p1: Skarmory', active: true, moves: [mv('thunderbolt'), boom] }] }) });
	const { usual, ...rest } = says('metagross');
	assert.equal(usual.per100, 12);
	const { usual: none, ...plain } = says('tyranitar');
	assert.equal(none, null);
	assert.deepEqual(rest, plain);
	assert.deepEqual(rest.intent.map((r) => r.p), intent().map((r) => r.p));
	assert.ok(Math.abs(sum(rest.intent) - 1) < 1e-9);
	// (replacing a fainted Pokemon they choose nothing)
	assert.equal(says('metagross', null).usual, null);

	// the words: a usual rate, who, how often, at which HP; that the forecast misses it only where it does
	assert.equal(N.usual(usual, 0.002), 'usual rate: strong players who carry it use it on about 12 in 100 turns below 34% HP; our forecast hardly ever expects it');
	assert.equal(N.usual(usual, 0.19), 'usual rate: strong players who carry it use it on about 12 in 100 turns below 34% HP');
	assert.equal(N.usual(explodes(them('regice', 20), [boom]), 0), 'usual rate: strong players who carry it use it on about 8 in 100 turns; our forecast hardly ever expects it');
	assert.equal(N.usualBrief(usual), 'usual rate: strong players who carry it use it on 12 in 100 turns');
	assert.match(N.usualFull(usual), /rated 1500 or more.*4,693 times on about 39,390 turns.*below 34% HP.*not the chance this turn.*unchanged\.$/s);
});
