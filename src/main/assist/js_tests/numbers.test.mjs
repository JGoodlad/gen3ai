// The words for the damage numbers, the sets the add-on assumes, and the labels of our own moves.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import '../extension/numbers.js';
import { assume, hiddenPowerTypes, likelyMoves, likeliestSpread } from '../extension/calc.js';
import { Decoder } from '../extension/decode.js';
import { calcStats } from '../extension/team.js';
import { ourSide } from '../extension/versus.js';

const N = globalThis.Gen3Numbers;
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const dmg = (o) => ({ kind: 'damage', name: 'Earthquake', pct: [31.2, 36.9], dmg: [125, 148], hp: 401, max_hp: 401, crit_pct: [62.3, 73.8], crit_in: 16, acc: 100, priority: 0, notes: [], ko: { one: 0, two: 0 }, ...o });

test('a move\'s line: the damage, then a KO only when there is one, each stated on its own', () => {
	assert.deepEqual(N.headline(dmg({})), { text: '31.2–36.9%', ko: '', tone: 'dmg', over: null });
	assert.equal(N.headline(dmg({ ko: { one: 0, two: 0.87109375 } })).ko, '2HKO 87%');
	assert.equal(N.headline(dmg({ ko: { one: 0, two: 1 } })).ko, '2HKO');
	assert.equal(N.headline(dmg({ ko: { one: 0.4375, two: 1 } })).ko, 'KO 44%');
	assert.equal(N.headline(dmg({ pct: [104, 122.6], ko: { one: 1, two: 1 } })).text, '104–123%');
	assert.equal(N.headline(dmg({ ko: { one: 1, two: 1 } })).ko, 'KO');
	// their HP is a percent bar: the chance is for the highest HP it allows, and says "at least" (ours is exact: nothing extra)
	assert.equal(N.headline(dmg({ hp_exact: false, ko: { one: 0.4375, two: 1 } })).ko, 'KO at least 44%');
	assert.equal(N.headline(dmg({ hp_exact: false, ko: { one: 0, two: 0.87109375 } })).ko, '2HKO at least 87%');
	assert.equal(N.headline(dmg({ hp_exact: false, ko: { one: 1, two: 1 } })).ko, 'KO');
	assert.equal(N.headline(dmg({ hp_exact: true, ko: { one: 0.4375, two: 1 } })).ko, 'KO 44%');
	assert.match(N.full(dmg({ hp_exact: false, ko: { one: 0.4375, two: 1 } }), 'Blissey'), /highest HP that bar allows \(401 of 401 with this set\), so it is at least this/);
	assert.deepEqual(N.headline({ kind: 'immune', why: 'Levitate' }), { text: 'no effect (Levitate)', ko: '', tone: 'none', over: null });
	assert.equal(N.headline({ kind: 'not_calculated', why: 'its power is drawn at random' }).tone, 'unknown');
	assert.equal(N.headline({ kind: 'not_calculated', why: 'its power is drawn at random' }).text, 'not calculated: its power is drawn at random');
	assert.equal(N.headline({ kind: 'status' }).text, '');
	assert.equal(N.headline({ kind: 'fixed', pct: [24.9, 24.9], ko: { one: 0, two: 0 } }).text, '24.9%');
});

test('a figure that leans on an assumed set leads with the range over the likely sets; the likeliest set follows', () => {
	const wide = dmg({ acc: 85, range: { pct: [28.1, 41], ko_one: [0, 0.0625], sets: 24, no_damage: 0 }, ko: { one: 0, two: 0.3, crit: 0.25 } });
	assert.deepEqual(N.headline(wide), { text: '28.1–41%', ko: 'KO: depends on their set, up to 6%', tone: 'dmg', over: 'over 24 likely sets' });
	assert.deepEqual(N.detail(wide), ['likeliest set 31.2–36.9%, 2HKO 30%', 'crit (1 in 16): 62.3–73.8%, KO 25%', '85% to hit']);
	assert.deepEqual(N.leading(wide), [28.1, 41]);
	// every likely set agrees (or there is one set): the figure stands alone, and nothing is repeated
	const one = dmg({ range: { pct: [31.2, 36.9], ko_one: [0, 0], sets: 12, no_damage: 0 } });
	assert.deepEqual([N.headline(one).text, N.headline(one).over, N.detail(one)], ['31.2–36.9%', null, ['crit (1 in 16): 62.3–73.8%']]);
	assert.equal(N.headline(dmg({ range: { pct: [28, 99.7], ko_one: [1, 1], sets: 9, no_damage: 0 }, ko: { one: 1, two: 1 } })).ko, 'KO');
	assert.equal(N.headline(dmg({ range: { pct: [28, 61], ko_one: [0, 0], sets: 9, no_damage: 0 }, ko: { one: 0, two: 0.9 } })).ko, '');
	assert.equal(N.headline(dmg({ hp_exact: false, range: { pct: [28, 61], ko_one: [0.25, 0.25], sets: 9, no_damage: 0 }, ko: { one: 0.25, two: 1 } })).ko, 'KO at least 25%');
	// ... and over sets that disagree, with only a percent bar to go by: each end is a floor ("up to 69%" would promise a
	// ceiling that is not there); a certain KO on the best set needs no "or more"
	const bar = (ko_one, o = {}) => N.headline(dmg({ hp_exact: false, range: { pct: [28, 61], ko_one, sets: 9, no_damage: 0 }, ko: { one: 0.25, two: 1 }, ...o })).ko;
	assert.equal(bar([0, 0.6875]), 'KO: depends on their set, up to 69% or more');
	assert.equal(bar([0.125, 0.6875]), 'KO: depends on their set, at least 13% to 69% or more');
	assert.equal(bar([0, 1]), 'KO: depends on their set, up to 100%');
	assert.equal(N.headline(dmg({ range: { pct: [28, 61], ko_one: [0, 0.6875], sets: 9, no_damage: 0 }, ko: { one: 0.25, two: 1 } })).ko, 'KO: depends on their set, up to 69%');
	assert.doesNotMatch(bar([0, 0.6875]), /0% to/);
	// crits and the chance to hit are stated on their own, never folded into either figure
	assert.deepEqual(N.detail(dmg({ crit_pct: undefined, crit_in: 0 })), ['cannot crit']);
	assert.deepEqual(N.detail(dmg({ hits: [2, 5], priority: 1, notes: ['always leaves 1 HP'] })).slice(0, 1), ['2 to 5 hits, total shown']);
	assert.ok(N.detail(dmg({ priority: -3 })).includes('moves late (priority -3)'));
	// an ability only some likely sets have (Levitate): the likeliest set takes nothing, the others up to 61%
	const lev = { kind: 'immune', why: 'Levitate', acc: 100, notes: [], range: { pct: [0, 61], ko_one: [0, 0], sets: 6, no_damage: 3 } };
	assert.deepEqual(N.headline(lev), { text: 'up to 61%', ko: '', tone: 'dmg', over: 'no effect on the likeliest set (Levitate); over 6 likely sets' });
	assert.deepEqual(N.detail(lev), ['no damage on 3 of the sets']);
	assert.deepEqual(N.detail({ kind: 'immune', why: 'its type', acc: 100, notes: [], range: { pct: [0, 0], ko_one: [0, 0], sets: 6, no_damage: 6 } }), []);
	// a range that says nothing the figure does not (Seismic Toss into our own Pokemon) is not shown
	const toss = { kind: 'fixed', pct: [25.8, 25.8], acc: 100, priority: 0, notes: [], ko: { one: 0, two: 1 }, range: { pct: [25.8, 25.8], ko_one: [0, 0], sets: 12, no_damage: 0 } };
	assert.deepEqual([N.headline(toss).text, N.headline(toss).over, N.detail(toss)], ['25.8%', null, []]);
	// a short window: the likeliest set and the chance to hit in a few words; a crit is one hover away, never blended in
	assert.deepEqual(N.brief({ ...wide, priority: 1 }), ['likeliest 31.2–36.9%', '85% to hit', 'priority +1']);
	assert.deepEqual(N.brief(one), []);
	// with room the grey part is as short (the panel's "likeliest set …, 2HKO 30% · crit (1 in 16): …" lines were the bulk
	// of its text): nothing of the long form but what a tooltip holds
	assert.deepEqual(N.shorter({ ...wide, priority: 1 }), N.brief({ ...wide, priority: 1 }));
	assert.deepEqual(N.shorter(one), []);
	for (const part of N.detail(wide)) assert.ok(N.full(wide, 'Swampert').includes(part), `one hover away: ${part}`);
});

// The defect in 1.2.0: their Hidden Power into our Swampert was answered only for the type the network leaned to; it can be Grass.
test('their Hidden Power leads with the type that does the most, by name, and the likeliest type follows', () => {
	const hp = dmg({ id: 'hiddenpower', name: 'Hidden Power Grass', pct: [60.1, 71.3], eff: 4, ko: { one: 0, two: 1 }, range: { pct: [55, 75.1], ko_one: [0, 0.3], sets: 12, no_damage: 0 },
		types: [{ type: 'Grass', p: 0.12, kind: 'damage', eff: 4, pct: [60.1, 71.3], ko_one: [0, 0.3] }, { type: 'Rock', p: 0.55, kind: 'damage', eff: 1, pct: [5.7, 7], ko_one: [0, 0] },
			{ type: 'Electric', p: 0.08, kind: 'immune', eff: 0, pct: null, ko_one: [0, 0] }],
		types_range: { pct: [0, 75.1], ko_one: [0, 0.3] } });
	assert.equal(N.headline(hp).text, 'Grass 4×: 55–75.1%');
	assert.equal(N.headline(hp).ko, 'KO: depends on their set, up to 30%');
	assert.deepEqual(N.detail(hp).slice(0, 3), ['likeliest type Rock (55%): 5.7–7%', 'all 3 likely types: 0–75.1%', 'likeliest set 60.1–71.3%, 2HKO']);
	assert.deepEqual(N.brief(hp).slice(0, 2), ['all types 0–75.1%', 'likeliest 60.1–71.3%']);
	assert.match(N.full(hp, 'Swampert'), /Its type is never shown\. By type: Grass 12%: 60\.1–71\.3%; Rock 55%: 5\.7–7%; Electric 8%: no effect\./);
	assert.ok(N.danger(hp));
	// when the worst type is also the likeliest, it says so instead of repeating it
	const same = { ...hp, types: [{ ...hp.types[0], p: 0.7 }, hp.types[1]] };
	assert.equal(N.detail(same)[0], 'Grass is also the likeliest type (70%)');
	// the short form with room keeps the likeliest type's figure in sight, before the range over all types
	assert.deepEqual(N.shorter(hp).slice(0, 3), ['likeliest type Rock (55%): 5.7–7%', 'all types 0–75.1%', 'likeliest 60.1–71.3%']);
	assert.equal(N.shorter(same)[0], 'Grass is also the likeliest type (70%)');
});

test('a move of theirs that can end what it hits is a danger, whatever its rank', () => {
	assert.ok(N.danger(dmg({ id: 'explosion' })));                                               // an Explosion, always
	assert.ok(N.danger(dmg({ ko: { one: 0.06, two: 1 } })));                                     // a KO on the likeliest set
	assert.ok(N.danger(dmg({ range: { pct: [30, 99], ko_one: [0, 0.4], sets: 9, no_damage: 0 } })));   // or on some likely set (Choice Band)
	assert.ok(N.danger({ kind: 'ohko', id: 'fissure' }));
	assert.ok(!N.danger(dmg({})));
	assert.ok(!N.danger({ kind: 'immune', why: 'its type', id: 'explosion', range: { pct: [0, 0], ko_one: [0, 0], sets: 6, no_damage: 6 } }));
	assert.ok(!N.danger({ kind: 'status', id: 'toxic' }));
});

test('who moves first: a plain answer only when every likely spread agrees', () => {
	const s = { ours: 280, theirs: 299, likely: [271, 328], possible: [212, 328], p_faster: 0.75, p_tie: 0, weighted: true, our_stage: 0, their_stage: 0, our_par: false, their_par: false, quick_claw: [false, false] };
	assert.equal(N.speed(s, 'they').first, 'unsure');
	assert.match(N.speed(s, 'they').text, /depends on their spread: you 280, they 299 \(271 to 328 over the likely spreads\)\. They are faster with 75% of the usual spreads\./);
	assert.equal(N.speed({ ...s, p_faster: 0 }, 'they').first, 'us');
	assert.equal(N.speed({ ...s, p_faster: 1, likely: [299, 328] }, 'they').first, 'them');
	assert.match(N.speed({ ...s, p_faster: 0.4, p_tie: 0.2 }, 'they').text, /tied with 20%/);
	assert.equal(N.speed({ ...s, theirs: 280 }, 'they', true).first, 'tie');
	// the one line the panel shows: the verdict, both numbers, and what bends them
	assert.equal(N.speed(s, 'they').short, 'Speed unsure: 280 vs 299 (271–328 likely); 75% of usual spreads outspeed you');
	assert.equal(N.speed({ ...s, p_faster: 0, theirs: 151, likely: [146, 182] }, 'they').short, 'You move first: 280 vs 151 (146–182 likely)');
	assert.equal(N.speed({ ...s, p_faster: 1, their_par: true, our_stage: -1, quick_claw: [true, false] }, 'they').short,
		'They move first: 280 vs 299 (271–328 likely) · they are paralysed, your Speed -1, your Quick Claw: first 1 turn in 5');
	assert.equal(N.speed({ ...s, theirs: 280 }, 'they', true).short, 'Speed tie, a coin flip: 280 vs 280');
	const d = N.speed({ ...s, their_par: true, their_stage: 1, quick_claw: [false, true] }, 'they').detail.join(' ');
	assert.match(d, /paralysed/);
	assert.match(d, /Their Speed is at \+1/);
	assert.match(d, /Quick Claw would move them first one turn in five/);
});

test('the default spread is the Smogon spread most consistent with the network\'s belief, and an edit replaces it', () => {
	const spreads = [['Jolly', [4, 252, 0, 0, 0, 252], 0.3], ['Adamant', [252, 252, 0, 0, 4, 0], 0.2], ['Modest', [252, 0, 0, 252, 0, 4], 0.1]];
	const sets = { species: { tyranitar: { spreads, items: [['leftovers', 'Leftovers', 0.6], ['choiceband', 'Choice Band', 0.3], ['lumberry', 'Lum Berry', 0.04]], abilities: [['sandstream', 'Sand Stream', 1]] } } };
	const believe = (i) => calcStats(tables, 'tyranitar', 100, spreads[i][1], [31, 31, 31, 31, 31, 31], spreads[i][0].toLowerCase());
	for (const i of [0, 1, 2]) assert.equal(likeliestSpread(tables, 'tyranitar', spreads, believe(i)), i);
	// the network gives no HP: between spreads its five stats fit equally, Smogon's usage decides (never the first listed)
	const twins = [['Bold', [0, 0, 252, 236, 0, 20], 0.02], ['Bold', [252, 0, 252, 0, 4, 0], 0.4], ['Bold', [0, 0, 252, 0, 4, 252], 0.05]];
	const blend = calcStats(tables, 'blissey', 100, [128, 0, 252, 100, 2, 10], [31, 31, 31, 31, 31, 31], 'bold');
	assert.equal(likeliestSpread(tables, 'blissey', twins, blend), 1);
	// a belief that is an average of two kinds of set (here exactly the rare spread's stats) does not beat Smogon's usual one,
	// while a clear disagreement does: a Speed the usual spread cannot reach
	assert.equal(likeliestSpread(tables, 'blissey', twins, calcStats(tables, 'blissey', 100, twins[0][1], [31, 31, 31, 31, 31, 31], 'bold')), 1);
	assert.equal(likeliestSpread(tables, 'blissey', twins, calcStats(tables, 'blissey', 100, twins[2][1], [31, 31, 31, 31, 31, 31], 'bold')), 2);
	// the network's belief about the NATURE is a probability and is used as one: Jolly at 83% beats a somewhat more used
	// Adamant spread (seen in the browser run: "Nature: Jolly 83%" beside numbers for an Adamant set), but not one used ten times as often
	const gyara = [['Adamant', [68, 252, 0, 0, 0, 188], 0.3], ['Jolly', [4, 252, 0, 0, 0, 252], 0.2], ['Jolly', [0, 252, 4, 0, 0, 252], 0.02]];
	const mid = calcStats(tables, 'gyarados', 100, [36, 252, 0, 0, 0, 220], [31, 31, 31, 31, 31, 31], 'hardy');
	const jolly = [{ name: 'Jolly', p: 0.83 }, { name: 'Adamant', p: 0.16 }];
	assert.equal(likeliestSpread(tables, 'gyarados', gyara, mid), 0);
	assert.equal(likeliestSpread(tables, 'gyarados', gyara, mid, jolly), 1);
	assert.equal(likeliestSpread(tables, 'gyarados', [gyara[0], gyara[2]], mid, jolly), 0);
	assert.equal(likeliestSpread(tables, 'gyarados', gyara, mid, [{ name: 'Adamant', p: 0.9 }, { name: 'Jolly', p: 0.05 }]), 0);
	const card = { id: 'tyranitar', stats: believe(1), nature: [{ name: 'Adamant', p: 0.6 }, { name: 'Jolly', p: 0.3 }], item: { seen: false, guesses: [{ id: 'choiceband', name: 'Choice Band', p: 0.5 }, { id: 'leftovers', name: 'Leftovers', p: 0.3 }, { id: 'lumberry', name: 'Lum Berry', p: 0.02 }] } };
	const a = assume(tables, sets, card);
	assert.deepEqual(a.question.spreads.map((x) => x.nature), ['Adamant', 'Jolly', 'Modest']);
	assert.deepEqual(a.question.items, ['choiceband', 'leftovers']);                // the network's first, then every likely one
	assert.deepEqual(a.question.src, { spread: 'assumed', item: 'assumed', ability: 'assumed' });
	assert.equal(a.shown.weight, 0.2);
	const e = assume(tables, sets, card, { nature: 'Careful', item: 'leftovers' });
	assert.deepEqual(e.question.spreads, [{ nature: 'Careful', evs: [252, 252, 0, 0, 4, 0], w: 1 }]);
	assert.deepEqual([e.question.items, e.question.src.spread, e.question.src.item], [['leftovers'], 'edited', 'edited']);
	assert.deepEqual(assume(tables, sets, { ...card, item: { seen: true, name: 'Leftovers' } }).question.items, []);   // shown: the reading has it
	const none = assume(tables, sets, { ...card, id: 'unown' });
	assert.ok(none.shown.noData && none.question.spreads.length === 1);
});

test('their moves to answer for: every one the network gives a tenth, its candidates for this turn, and a usual Explosion', () => {
	const card = { open: 2, hpType: 'Grass', seen: [{ id: 'hiddenpower' }, { id: 'earthquake' }], guesses: [{ id: 'rockslide', p: 0.6 }, { id: 'hiddenpower', p: 0.3 }, { id: 'toxic', p: 0.25 }, { id: 'rest', p: 0.11 }, { id: 'curse', p: 0.09 }] };
	assert.deepEqual(likelyMoves(card), ['rockslide', 'toxic', 'rest']);
	assert.deepEqual(likelyMoves(card, ['earthquake', 'meteormash', 'hiddenpowergrass']), ['rockslide', 'toxic', 'rest', 'meteormash']);
	// Explosion and Self-Destruct are answered for whenever Smogon lists them for the species (the defect in 1.2.0: no number for an Explosion)
	assert.deepEqual(likelyMoves(card, [], ['meteormash', 'explosion', 'selfdestruct']), ['rockslide', 'toxic', 'rest', 'explosion', 'selfdestruct']);
	assert.deepEqual(likelyMoves({ ...card, open: 0, guesses: [] }, [], ['explosion']), []);       // all four moves shown: nothing more to answer for
	// the types their Hidden Power may have: the ones the network gives a real chance, or all sixteen when it says nothing
	assert.deepEqual(hiddenPowerTypes({ hpTypes: [{ type: 'Rock', p: 0.55 }, { type: 'Grass', p: 0.12 }] }), [['rock', 0.55], ['grass', 0.12]]);
	assert.equal(hiddenPowerTypes({ hpTypes: [] }).length, 16);
	assert.equal(hiddenPowerTypes({}).length, 16);
});

// The defect seen in 1.1.0: "Our pick" said "Hidden Power Ice 70" while "Their sets" said "Hidden Power Ice".
test('our own Hidden Power is named without its power, as everywhere else in the panel', () => {
	const d = new Decoder(tables);
	const logp = new Float32Array(11).fill(-20);
	logp[6] = Math.log(0.7);
	logp[7] = Math.log(0.2);
	logp[0] = Math.log(0.1);
	const frame = { mask: [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], tokens: { 0: 'switch Nick', 6: 'move hiddenpowerice', 7: 'move return' } };
	const request = { active: [{ moves: [{ move: 'Hidden Power Ice 70', id: 'hiddenpowerice70' }, { move: 'Return 102', id: 'return102' }] }], side: { pokemon: [{ ident: 'p1: Nick', details: 'Swampert, M' }] } };
	const pick = d.pick({ logp }, frame, request);
	assert.deepEqual(pick.map((r) => r.label), ['Hidden Power Ice', 'Return 102', 'Switch to Swampert (Nick)']);
	assert.deepEqual(pick.map((r) => [r.id, r.nick]), [['hiddenpowerice', null], ['return', null], [null, 'Nick']]);
});

test('our side of the turn before: our pick, what the player chose, and only whether they were the same', () => {
	const mine = { id: 'battle-gen3ou-1#6', turn: 21, top: { token: 'move surf', label: 'Surf', p: 0.7 }, labels: { 'move surf': 'Surf', 'move icebeam': 'Ice Beam', 'switch Skarm': 'switch to Skarmory (Skarm)' } };
	assert.deepEqual(ourSide(mine, { id: mine.id, token: 'move surf', text: 'move 1' }), { pick: 'Surf', pickP: 0.7, chose: 'Surf', same: true, inferred: false, refused: false });
	assert.deepEqual(ourSide(mine, { id: mine.id, token: 'switch Skarm', text: 'switch 3' }), { pick: 'Surf', pickP: 0.7, chose: 'switch to Skarmory (Skarm)', same: false, inferred: false, refused: false });
	// a choice the server turned down is said as that, and is still the one that was tried
	assert.deepEqual(ourSide(mine, { id: mine.id, token: 'switch Skarm', text: 'switch 3', inferred: false, refused: true }), { pick: 'Surf', pickP: 0.7, chose: 'switch to Skarmory (Skarm)', same: false, inferred: false, refused: true });
	// a choice read from the battle (the click was not seen) is marked, and is never passed off as a click
	assert.deepEqual(ourSide(mine, { id: mine.id, token: 'move surf', text: null, inferred: true }), { pick: 'Surf', pickP: 0.7, chose: 'Surf', same: true, inferred: true, refused: false });
	// a choice for another decision, or one the reader could not name, is not this turn's
	assert.equal(ourSide(mine, { id: 'battle-gen3ou-1#5', token: 'move surf', text: 'move 1' }).chose, null);
	assert.equal(ourSide(mine, { id: mine.id, token: null, text: 'move 9' }).chose, null);
	assert.equal(ourSide(mine, null).chose, null);
	assert.equal(ourSide(null, { id: mine.id, token: 'move surf' }), null);
	assert.equal(ourSide({ ...mine, top: null }, null), null);
});
