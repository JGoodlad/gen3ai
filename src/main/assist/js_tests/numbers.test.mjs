// The words for the damage numbers, the sets the add-on assumes, and the labels of our own moves.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import '../extension/numbers.js';
import { assume, likelyMoves, likeliestSpread } from '../extension/calc.js';
import { Decoder } from '../extension/decode.js';
import { calcStats } from '../extension/team.js';

const N = globalThis.Gen3Numbers;
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const dmg = (o) => ({ kind: 'damage', name: 'Earthquake', pct: [31.2, 36.9], dmg: [125, 148], hp: 401, max_hp: 401, crit_pct: [62.3, 73.8], crit_in: 16, acc: 100, priority: 0, notes: [], ko: { one: 0, two: 0 }, ...o });

test('a move\'s line: the damage, then a KO only when there is one, each stated on its own', () => {
	assert.deepEqual(N.headline(dmg({})), { text: '31.2–36.9%', ko: '', tone: 'dmg' });
	assert.equal(N.headline(dmg({ ko: { one: 0, two: 0.87109375 } })).ko, '2HKO 87%');
	assert.equal(N.headline(dmg({ ko: { one: 0, two: 1 } })).ko, '2HKO');
	assert.equal(N.headline(dmg({ ko: { one: 0.4375, two: 1 } })).ko, 'KO 44%');
	assert.equal(N.headline(dmg({ pct: [104, 122.6], ko: { one: 1, two: 1 } })).text, '104–123%');
	assert.equal(N.headline(dmg({ ko: { one: 1, two: 1 } })).ko, 'KO');
	assert.deepEqual(N.headline({ kind: 'immune', why: 'Levitate' }), { text: 'no effect (Levitate)', ko: '', tone: 'none' });
	assert.equal(N.headline({ kind: 'not_calculated', why: 'its power is drawn at random' }).tone, 'unknown');
	assert.equal(N.headline({ kind: 'not_calculated', why: 'its power is drawn at random' }).text, 'not calculated: its power is drawn at random');
	assert.equal(N.headline({ kind: 'status' }).text, '');
	assert.equal(N.headline({ kind: 'fixed', pct: [24.9, 24.9], ko: { one: 0, two: 0 } }).text, '24.9%');
});

test('crits, accuracy and the range over sets are never folded into the headline', () => {
	const d = N.detail(dmg({ acc: 85, range: { pct: [28.1, 41], ko_one: [0, 0.0625], sets: 24, no_damage: 0 }, ko: { one: 0, two: 0.3, crit: 0.25 } }));
	assert.deepEqual(d, ['28.1–41% over 24 likely sets, KO 0% to 6%', 'crit (1 in 16): 62.3–73.8%, KO 25%', '85% to hit']);
	assert.deepEqual(N.detail(dmg({ crit_pct: undefined, crit_in: 0 })), ['cannot crit']);
	// a short window gets the range over the sets and the chance to hit in a few words; a crit is one hover away, never blended in
	assert.deepEqual(N.brief(dmg({ acc: 85, priority: 1, range: { pct: [28.1, 41], ko_one: [0, 0.0625], sets: 24, no_damage: 0 } })), ['sets 28.1–41%', '85% to hit', 'priority +1']);
	assert.deepEqual(N.brief(dmg({ range: { pct: [31.2, 36.9], ko_one: [0, 0], sets: 12, no_damage: 0 } })), []);
	assert.deepEqual(N.detail(dmg({ hits: [2, 5], priority: 1, notes: ['always leaves 1 HP'] })).slice(0, 1), ['2 to 5 hits, total shown']);
	assert.ok(N.detail(dmg({ priority: -3 })).includes('moves late (priority -3)'));
	assert.deepEqual(N.detail({ kind: 'immune', why: 'its type', acc: 100, notes: [], range: { pct: [0, 0], ko_one: [0, 0], sets: 6, no_damage: 6 } }), []);
	// a range that says nothing the headline does not (Seismic Toss into our own Pokemon) is not repeated
	const toss = { kind: 'fixed', pct: [25.8, 25.8], acc: 100, priority: 0, notes: [], ko: { one: 0, two: 1 }, range: { pct: [25.8, 25.8], ko_one: [0, 0], sets: 12, no_damage: 0 } };
	assert.deepEqual(N.detail(toss), []);
	assert.equal(N.detail({ ...toss, range: { ...toss.range, pct: [22.1, 31] } }).length, 1);
	assert.match(N.detail({ kind: 'immune', why: 'Levitate', acc: 100, notes: [], range: { pct: [0, 61], ko_one: [0, 0], sets: 6, no_damage: 3 } })[0], /0–61% over 6 likely sets, none on 3/);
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

test('their likely moves: what the network gives a fifth or more, and a shown Hidden Power with its believed type', () => {
	const card = { open: 2, hpType: 'Grass', seen: [{ id: 'hiddenpower' }, { id: 'earthquake' }], guesses: [{ id: 'rockslide', p: 0.6 }, { id: 'hiddenpower', p: 0.3 }, { id: 'toxic', p: 0.25 }, { id: 'rest', p: 0.21 }, { id: 'curse', p: 0.1 }] };
	assert.deepEqual(likelyMoves(card), ['rockslide', 'hiddenpowergrass', 'toxic', 'hiddenpowergrass']);
	assert.deepEqual(likelyMoves({ ...card, hpType: null, seen: [] }), ['rockslide', 'hiddenpower', 'toxic']);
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
