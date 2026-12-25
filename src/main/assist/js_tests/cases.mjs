// The permanent cases (`testdata/cases/*.json`, recorded by `e2e/make_case.mjs`): defects seen in real games, each as
// a short battle read by the add-on's own reader, with what the panel must say at the decision where it went wrong.
//   node cases.mjs READER.wasm DATA_DIR SETS.json [--print]
// The sets are assumed as the add-on assumes them (Smogon's usage; no network here, so its belief is the usual spread),
// and again with the other side's true set entered. Any failed expectation exits 1 with the case and the reason.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import '../extension/numbers.js';
import { assume, hiddenPowerTypes, likelyMoves } from '../extension/calc.js';
import { loadReader } from '../extension/reader.js';
import { BattleSession } from '../extension/session.js';
import { calcStats, moveKey, parsePacked, toID } from '../extension/team.js';

const [wasm, data, setsFile, flag] = process.argv.slice(2);
const N = globalThis.Gen3Numbers;
const tables = JSON.parse(fs.readFileSync(new URL('../extension/tables.json', import.meta.url)));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(data, n)))]));
const open = await loadReader(fs.readFileSync(wasm), files);
const sets = JSON.parse(fs.readFileSync(setsFile, 'utf8'));
const load = (name) => JSON.parse(fs.readFileSync(new URL(`../testdata/cases/${name}.json`, import.meta.url)));

/** The question the add-on would ask with no network: for each species its usual spread, items and abilities, its usual
 *  dangerous moves, and for a Hidden Power the types `hp` gives (default: all sixteen). */
function assumed(hp = {}, more = {}) {
	const q = { sets: {}, moves: {}, hp_types: {} };
	for (const [id, s] of Object.entries(sets.species)) {
		const top = s.spreads[0];
		const card = { id, stats: calcStats(tables, id, 100, top[1], [31, 31, 31, 31, 31, 31], top[0].toLowerCase()), nature: null, item: { seen: false, guesses: [] }, guesses: [], seen: [], open: 4,
			hpTypes: hp[id] || [] };
		q.sets[id] = assume(tables, sets, card).question;
		q.moves[id] = likelyMoves(card, more[id] || [], tables.usage_moves[id] || []);      // (`more`: moves the network would name)
		q.hp_types[id] = hiddenPowerTypes(card);
	}
	return q;
}
/** The same with the other side's true sets entered, as a player who knew them would. */
function truth(rec) {
	const q = { sets: {}, moves: {} };
	for (const m of parsePacked(rec.foe)) {
		const id = toID(m.species);
		q.sets[id] = { spreads: [{ nature: m.nature[0].toUpperCase() + m.nature.slice(1), evs: m.evs, w: 1 }], ivs: m.ivs, items: [m.item], abilities: [toID(m.ability)],
			src: { spread: 'edited', item: 'edited', ability: 'edited' } };
		q.moves[id] = m.moves.map(moveKey);
	}
	return q;
}

/** Read the record; at each decision ask with `question`. -> {turn: answer} (the answer at the decision that opens that turn). */
async function read(rec, question) {
	const calc = await open({ side: 'p1', name: rec.name, team: rec.team }, []);
	const none = { feed: async () => ({ frame: null }), choose: async () => {}, label: async () => ({ label: null }), close: async () => {}, replayed: { frame: null, at: null, label: null } };
	const s = new BattleSession({ room: rec.room, tables, account: rec.name, teams: () => [rec.team], open: async () => none });
	const at = {};
	let applied = 0;
	for (const msg of rec.messages) {
		await s.onMessage(msg);
		for (; applied < s.ops.length; applied++) if (s.ops[applied].w) await calc.feedCalc(s.ops[applied].w, question);
		if (msg.some((ln) => ln.startsWith('|request|')) && !s.request?.wait) {
			const r = await calc.calc(question);
			assert.ok(!r.error, r.error);
			at[r.turn] = r;
		}
	}
	return at;
}
const mine = (r, id) => r.out.find((x) => x.active).moves.find((m) => m.id === id);
const theirs = (r, id) => r.in.find((x) => x.active).moves.find((m) => m.id === id || (id === 'hiddenpower' && m.id.startsWith('hiddenpower')));
const facts = {};
const cases = {
	// Their Magneton made a Substitute; 1.2.0 said our Earthquake was a KO.
	async substitute(rec) {
		for (const [name, q] of [['assumed', assumed()], ['true set', truth(rec)]]) {
			const at = await read(rec, q);
			// turn 2: the Substitute is up and untouched
			let eq = mine(at[2], 'earthquake');
			const foe = at[2].them.find((m) => m.active);
			assert.deepEqual(foe.sub, [eq.sub.full, eq.sub.full, eq.sub.full], `${name}: an untouched Substitute is whole`);
			assert.equal(eq.sub.full, Math.floor(foe.hp[1] / 4));
			assert.equal(N.headline(eq).text, 'breaks its Substitute');
			// no KO through a Substitute: the first Earthquake breaks it, and only a second one reaches the Pokemon
			assert.equal(eq.ko.one, 0, `${name}: no KO through a Substitute`);
			assert.equal(N.headline(eq).ko, 'a second use then KOs');
			assert.doesNotMatch(`${N.headline(eq).text} ${N.headline(eq).ko}`, /^KO|2HKO/);
			assert.ok(eq.pct[0] > 200, 'the damage it would do without it is still there');
			assert.match(N.detail(eq)[0], /^without the Substitute \d/);
			assert.deepEqual(N.headline(mine(at[2], 'toxic')), { text: 'stopped by its Substitute', ko: '', tone: 'none', over: null });
			assert.equal(mine(at[2], 'protect').kind, 'status');           // aimed at ourselves: the Substitute is nothing to it
			// turn 3: it took one Ice Beam and held. What is left is a range, lower than whole, and never under 1
			const ice2 = mine(at[2], 'icebeam');
			const ice3 = mine(at[3], 'icebeam');
			const [lo, hi, full] = at[3].them.find((m) => m.active).sub;
			assert.ok(lo >= 1 && lo <= hi && hi < full, `${name}: a damaged Substitute has less than ${full} left (${lo} to ${hi})`);
			assert.equal(hi, full - ice2.dmg[0]);
			assert.equal(lo, Math.max(1, full - ice2.dmg[1]));
			assert.deepEqual(ice3.sub.hp, [lo, hi]);
			assert.equal(N.headline(mine(at[3], 'earthquake')).text, 'breaks its Substitute');
			assert.equal(mine(at[3], 'earthquake').ko.one, 0);
			// turn 4: our Toxic was stopped (the record's own lines say so), and the Substitute stands as it was
			assert.ok(rec.messages.flat().includes('|move|p1a: Swampert|Toxic||[still]'));
			assert.deepEqual(at[4].them.find((m) => m.active).sub, [lo, hi, full]);
			// the second Ice Beam then broke it, as the panel allowed: its chance to break was above nothing
			assert.ok(mine(at[4], 'icebeam').sub.breaks[1] > 0, `${name}: the Ice Beam that broke it could break it`);
			assert.ok(rec.messages.flat().includes('|-end|p2a: Magneton|Substitute'));
			// turn 5: no Substitute: the Earthquake is a KO again, and it was
			eq = mine(at[5], 'earthquake');
			assert.equal(eq.sub, undefined);
			assert.equal(at[5].them.find((m) => m.active).sub, undefined);
			assert.equal(N.headline(eq).ko, 'KO');
			facts[`substitute, ${name}`] = { whole: full, after_one_ice_beam: [lo, hi], ice_beam: ice2.dmg, ice_beam_breaks_it: mine(at[4], 'icebeam').sub.breaks, earthquake: N.headline(mine(at[2], 'earthquake')) };
		}
	},
	// Their Metagross used Hidden Power (Grass) on our Swampert: 1.2.0 answered only for the type the network leaned to.
	async hidden_power(rec) {
		const belief = { metagross: [{ type: 'Rock', p: 0.55 }, { type: 'Grass', p: 0.12 }, { type: 'Fire', p: 0.1 }, { type: 'Ice', p: 0.08 }, { type: 'Bug', p: 0.05 }] };
		const expects = { metagross: ['hiddenpower'] };            // the network named it among their moves
		const at = await read(rec, assumed(belief, expects));
		const hp = theirs(at[2], 'hiddenpower');
		const did = (100 * (401 - 95)) / 401;                        // the record: 401 -> 95
		assert.equal(hp.types[0].type, 'Grass', 'the type that does the most to Swampert comes first');
		assert.equal(hp.types[0].eff, 4);
		assert.match(N.headline(hp).text, /^Grass 4×: /);
		assert.equal(hp.types.length, 5);
		const rock = hp.types.find((t) => t.type === 'Rock');
		assert.ok(rock.pct[1] < 15 && did > 5 * rock.pct[1], 'the likeliest type alone (what 1.2.0 showed) is a fraction of what happened');
		assert.match(N.detail(hp)[0], /^likeliest type Rock \(55%\): /);
		assert.ok(hp.types_range.pct[1] >= hp.pct[1] && hp.types_range.pct[0] <= rock.pct[0]);
		// with no belief at all every type is covered, and Grass still leads
		const blind = theirs((await read(rec, assumed({}, expects)))[2], 'hiddenpower');
		assert.equal(blind.types.length, 16);
		assert.equal(blind.types[0].type, 'Grass');
		// with the true set entered the type is known, and the hit is one of the rolls
		const t = theirs((await read(rec, truth(rec)))[2], 'hiddenpower');
		assert.equal(t.types, undefined);
		assert.equal(t.name, 'Hidden Power Grass');
		assert.ok(t.rolls.includes(401 - 95), 'the damage that followed is one of the true set\'s rolls');
		facts.hidden_power = { did: Math.round(did * 10) / 10, headline: N.headline(hp), detail: N.detail(hp).slice(0, 3), true_set: t.pct, inside_assumed_range: did >= hp.types_range.pct[0] && did <= hp.types_range.pct[1] };
	},
	// Their Metagross used Explosion on our Tyranitar (55%): 1.2.0 had no number for it on screen.
	async explosion(rec) {
		const at = await read(rec, assumed());
		const boom = theirs(at[2], 'explosion');
		const did = (100 * (325 - 110)) / 387;
		assert.ok(boom, 'an Explosion Smogon lists for the species is answered for before it is shown');
		assert.equal(boom.src, 'likely');
		assert.equal(boom.kind, 'damage');
		assert.ok(N.danger(boom), 'and is a danger whatever its rank');
		assert.ok(boom.pct[1] > 30);
		const t = theirs((await read(rec, truth(rec)))[2], 'explosion');
		assert.ok(t.rolls.includes(325 - 110), 'the damage that followed is one of the true set\'s rolls');
		facts.explosion = { did: Math.round(did * 10) / 10, headline: N.headline(boom), detail: N.detail(boom).slice(0, 2), true_set: t.pct, inside_assumed_range: did >= N.leading(boom)[0] && did <= N.leading(boom)[1] };
	},
};
let failed = 0;
for (const [name, run] of Object.entries(cases)) {
	try {
		await run(load(name));
	} catch (e) {
		failed++;
		console.log(`FAILED ${name}: ${e.message}`);
	}
}
console.log(JSON.stringify({ cases: Object.keys(cases).length, failed, facts }, null, flag === '--print' ? 1 : 0));
process.exit(failed ? 1 : 0);
