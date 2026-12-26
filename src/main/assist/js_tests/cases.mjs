// The permanent cases (`testdata/cases/*.json`, recorded by `e2e/make_case.mjs`): defects seen in real games, each as
// a short battle read by the add-on's own reader, with what the panel must say at the decision where it went wrong.
//   node cases.mjs READER.wasm DATA_DIR SETS.json [--print]
// The sets are assumed as the add-on assumes them (Smogon's usage; no network here, so its belief is the usual spread),
// and again with the other side's true set entered. Any failed expectation exits 1 with the case and the reason.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import '../extension/numbers.js';
import { annotate } from '../extension/advice.js';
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
	// Their Metagross used Explosion on our Tyranitar: 1.2.0 had no number for it on screen.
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
	// Our Skarmory against a Magneton, after a Protect that worked: the picks are a switch (Magnet Pull holds a
	// Steel type in) and Protect again (half the time after one success): neither can simply be played.
	async trapped(rec) {
		const at = await read(rec, assumed());
		const pick = (r, rows) => annotate({ pick: rows, intent: [{ kind: 'move', id: 'sonicboom', label: 'Sonic Boom', seen: true, p: 0.9 }, { kind: 'switch', id: 'snorlax', label: 'Switch to Snorlax', seen: false, p: 0.1 }], calc: r, mons: [] });
		const rows = [{ kind: 'switch', token: 'switch Blissey', label: 'Switch to Blissey', nick: 'Blissey', id: null, p: 0.55 }, { kind: 'move', token: 'move protect', label: 'Protect', id: 'protect', p: 0.3 },
			{ kind: 'switch', token: 'switch Zangoose', label: 'Switch to Zangoose', nick: 'Zangoose', id: null, p: 0.1 }, { kind: 'move', token: 'move toxic', label: 'Toxic', id: 'toxic', p: 0.05 }];
		// turn 7: Skarmory (313/333) has just come in; the request says "maybe trapped"; their ability has not been shown
		let r = at[7];
		assert.deepEqual(r.us.find((m) => m.active).hp, [313, 333]);
		assert.equal(r.them.find((m) => m.active).hp_pct, 1);
		assert.equal(r.them.find((m) => m.active).ability.src, 'assumed', 'their ability was never shown: Magnet Pull is an assumption');
		assert.deepEqual(r.trap.ours, { verdict: 'likely', p: sets.species.magneton.abilities.find(([id]) => id === 'magnetpull')[2], by: 'Magnet Pull', request: 'maybe' });
		assert.ok(r.trap.ours.p > 0.99 && r.trap.ours.p < 1, 'Smogon\'s share as it is: a gen 3 Magneton can have Sturdy, so this is never "certain"');
		assert.equal(r.trap.theirs, null);
		let a = pick(r, rows);
		// the switches are marked and listed below what can happen; every percentage is the network's own
		assert.deepEqual(a.pick.map((x) => [x.token, x.p, x.mark?.kind ?? null]), [['move protect', 0.3, null], ['move toxic', 0.05, null], ['switch Blissey', 0.55, 'trapped'], ['switch Zangoose', 0.1, 'trapped']]);
		assert.equal(a.pick.reduce((sum, x) => sum + x.p, 0), 1, 'nothing is taken out and nothing is rescaled');
		assert.equal(N.mark(a.pick[2].mark, 'Magneton'), 'likely trapped: Magnet Pull (>99% of Magneton)');
		assert.equal(N.held(a.ours, 'ours', 'Magneton'), 'You are likely held in by Magneton\'s Magnet Pull (>99% of Magneton have it, by Smogon\'s usage): a switch would then be refused. The network gave switches 65%.');
		assert.deepEqual(r.protect.ours, { n: 0, chance: 1 });
		// Toxic cannot poison a Steel type: said, with what it is for (nothing: Snorlax is not seen yet)
		assert.deepEqual(a.pick[1].dead, { why: 'Poison and Steel types cannot be poisoned', fails: mine(r, 'toxic').range.sets, sets: mine(r, 'toxic').range.sets, all: true });
		assert.equal(N.purpose(a.pick[1], mine(r, 'toxic'), null, 'Magneton'), 'fails on Magneton (Poison and Steel types cannot be poisoned)');
		// turn 8: the Protect of turn 7 worked (the record's own lines), so the next one works half the time
		assert.ok(rec.messages.flat().includes('|-activate|p1a: Skarmory|Protect'));
		r = at[8];
		assert.deepEqual(r.protect.ours, { n: 1, chance: 0.5 });
		assert.equal(mine(r, 'protect').chance, 0.5);
		a = pick(r, rows);
		assert.deepEqual([a.pick[0].token, a.pick[0].chance, a.pick[0].unsure], ['move protect', 0.5, true]);
		assert.match(N.repeat(a.pick[0].chance, false), /^works 50% now: you used a protecting move last turn/);
		// ... it then failed (the record), which starts the count again: turn 9 is a sure Protect
		assert.ok(rec.messages.flat().includes('|move|p1a: Skarmory|Protect||[still]'));
		// turn 9: the switch was refused and the request came again as "trapped": certain, and the switches are gone
		r = at[9];
		assert.ok(rec.messages.flat().includes('|error|[Unavailable choice] Can\'t switch: The active Pokémon is trapped'));
		assert.deepEqual(r.protect.ours, { n: 0, chance: 1 });
		assert.deepEqual(r.trap.ours, { verdict: 'certain', p: null, by: 'Magnet Pull', request: 'trapped' });
		a = pick(r, rows.filter((x) => x.kind === 'move'));       // (the corrected request lists no switch)
		assert.equal(N.held(a.ours, 'ours', 'Magneton'), 'You cannot switch: held in by Magneton\'s Magnet Pull.');
		// turn 10: the server says only "maybe" again, but the Magneton that refused the switch is still out: still certain.
		// The switches the request lists again are taken out, and the share the network gave them is said, not hidden.
		r = at[10];
		assert.deepEqual(r.trap.ours, { verdict: 'certain', p: null, by: 'Magnet Pull', request: 'maybe' });
		a = pick(r, rows);
		assert.deepEqual(a.pick.map((x) => [x.token, x.p]), [['move protect', 0.3], ['move toxic', 0.05]], 'the moves keep the network\'s own figures');
		assert.ok(Math.abs(a.ours.removed - 0.65) < 1e-9);
		assert.equal(N.held(a.ours, 'ours', 'Magneton'), 'You cannot switch: held in by Magneton\'s Magnet Pull. The network gave switches 65%; its other figures are shown unchanged.');
		// before Skarmory came in nothing of ours was held: no mark on Blissey (not a Steel type), and none while replacing
		assert.equal(at[1].trap.ours, null);
		assert.equal(at[4].trap.ours, null);
		// with their true set entered the ability is known: certain from the first request, by the simulator's rule
		const t = (await read(rec, truth(rec)))[7];
		assert.deepEqual(t.trap.ours, { verdict: 'certain', p: null, by: 'Magnet Pull', request: 'maybe' });
		facts.trapped = { turn7: at[7].trap.ours, turn8_protect: at[8].protect.ours, turn9: at[9].trap.ours, turn10: at[10].trap.ours, words: N.held(pick(at[7], rows).ours, 'ours', 'Magneton') };
	},
	// Taunt in gen 3: two turns, every move that does no damage.
	async taunt(rec) {
		const at = await read(rec, assumed({}, { jirachi: ['calmmind', 'wish', 'psychic'] }));
		const cannot = (moves) => Object.fromEntries(moves.map((m) => [m.id, m.cannot?.why ?? null]));
		// turn 2: OUR Skarmory is taunted (the request disables the moves; the panel says why and for how long)
		let r = at[2];
		assert.deepEqual(cannot(r.out.find((x) => x.active).moves), { taunt: 'Taunt', spikes: 'Taunt', drillpeck: null, roar: 'Taunt' });
		assert.deepEqual(r.us.find((m) => m.active).said, ['taunted: no status moves this turn (the Taunt ends after it)']);
		assert.deepEqual(r.them.find((m) => m.active).said, []);
		// turn 3: it is over (the record's own line), and nothing is marked
		assert.ok(rec.messages.flat().includes('|-end|p1a: Skarmory|move: Taunt|[silent]'));
		assert.deepEqual(cannot(at[3].out.find((x) => x.active).moves), { taunt: null, spikes: null, drillpeck: null, roar: null });
		// turn 4: THEIR Jirachi is taunted. Calm Mind, Wish and Taunt cannot be chosen; Psychic can.
		r = at[4];
		assert.deepEqual(cannot(r.in.find((x) => x.active).moves), { taunt: 'Taunt', calmmind: 'Taunt', wish: 'Taunt', psychic: null });
		assert.deepEqual(r.them.find((m) => m.active).said, ['taunted: no status moves this turn (the Taunt ends after it)']);
		const intent = [{ kind: 'move', id: 'psychic', label: 'Psychic', seen: false, p: 0.89 }, { kind: 'move', id: 'calmmind', label: 'Calm Mind', seen: true, p: 0.03 }, { kind: 'switch', id: 'snorlax', label: 'Switch to Snorlax', seen: false, p: 0.08 }];
		const a = annotate({ pick: [{ kind: 'move', token: 'move taunt', label: 'Taunt', id: 'taunt', p: 0.6 }, { kind: 'move', token: 'move drillpeck', label: 'Drill Peck', id: 'drillpeck', p: 0.4 }], intent, calc: r, mons: [] });
		// the row keeps the network's 3%, is marked, and stands below what can happen
		assert.deepEqual(a.intent.map((x) => [x.id, x.p, x.mark ? N.mark(x.mark) : null]), [['psychic', 0.89, null], ['snorlax', 0.08, null], ['calmmind', 0.03, 'cannot be used: Taunt']]);
		// and our own Taunt would do nothing now: it is already taunted
		assert.equal(N.purpose(a.pick[0], mine(r, 'taunt'), null, 'Jirachi'), 'fails on Jirachi (already taunted)');
		// the Taunt of turn 3 landed after Jirachi had moved, so it covered turn 4 only: on turn 5 it is over
		assert.ok(rec.messages.flat().includes('|-end|p2a: Jirachi|move: Taunt|[silent]'));
		assert.deepEqual(cannot(at[5].in.find((x) => x.active).moves), { taunt: null, calmmind: null, psychic: null, wish: null });
		assert.deepEqual(at[5].them.find((m) => m.active).said, []);
		facts.taunt = { turn4: cannot(at[4].in.find((x) => x.active).moves), said: at[4].them.find((m) => m.active).said };
	},
	// The pick was a status move that could do nothing to their active Pokemon: it was meant for the one they would bring in.
	async fails_on(rec) {
		const at = await read(rec, assumed());
		const into = (r, to, id) => r.out.find((x) => x.to === to).moves.find((m) => m.id === id);
		const expects = (to, p) => [{ kind: 'switch', id: to.toLowerCase(), label: `Switch to ${to}`, seen: true, p }, { kind: 'move', id: 'crosschop', label: 'Cross Chop', seen: false, p: 1 - p }];
		const row = (id, label) => ({ kind: 'move', token: `move ${id}`, label, id, p: 0.5 });
		const say = (r, id, label, to, p, foe) => {
			const a = annotate({ pick: [row(id, label)], intent: expects(to, p), calc: r, mons: [] }).pick[0];
			return N.purpose(a, mine(r, id), into(r, to.toLowerCase(), id), foe);
		};
		// turn 2: Machamp is badly poisoned (our Toxic, the record). Will-O-Wisp does nothing to it; it burns Nidoking.
		let r = at[2];
		assert.equal(r.them.find((m) => m.active).status, 'tox');
		assert.equal(say(r, 'willowisp', 'Will-O-Wisp', 'Nidoking', 0.93, 'Machamp'), 'fails on Machamp (already badly poisoned); burns Nidoking if they switch to it (93%)');
		assert.equal(into(r, 'nidoking', 'willowisp').acc, 75, 'and the chance to hit is stated apart');
		// Toxic again does nothing to either: Nidoking is a Poison type
		assert.equal(say(r, 'toxic', 'Toxic', 'Nidoking', 0.93, 'Machamp'), 'fails on Machamp (already badly poisoned); does nothing to Nidoking either (Poison and Steel types cannot be poisoned), their likeliest switch (93%)');
		// a damaging pick that works says what it does to the Pokemon expected in only when a switch is expected
		assert.match(say(r, 'sludgebomb', 'Sludge Bomb', 'Nidoking', 0.93, 'Machamp'), /^[\d.–]+% to Nidoking.* if they switch to it \(93%\)$/);
		assert.equal(say(r, 'sludgebomb', 'Sludge Bomb', 'Nidoking', 0.2, 'Machamp'), '');
		// turn 4: Machamp sleeps on their bench by its own Rest. That is not Sleep Clause's business: Spore works on Celebi
		// (and did, the record), and Leech Seed does nothing to a Grass type.
		r = at[4];
		assert.ok(rec.messages.flat().includes('|-status|p2a: Machamp|slp|[from] move: Rest') && rec.messages.flat().includes('|-status|p2a: Celebi|slp|[from] move: Spore'));
		assert.deepEqual(mine(r, 'spore').effect, { does: 'puts to sleep', fails: null });
		assert.deepEqual(mine(r, 'leechseed').effect, { does: 'seeds', fails: 'Grass types are immune to it' });
		// turn 5: Celebi sleeps by our Spore. Another Spore does nothing to it; into Nidoking it works, because Celebi's
		// Natural Cure wakes it as it leaves (it did: the record's Spore on Snorlax landed)
		r = at[5];
		assert.deepEqual(mine(r, 'spore').effect, { does: 'puts to sleep', fails: 'already asleep' });
		assert.deepEqual(into(r, 'nidoking', 'spore').effect, { does: 'puts to sleep', fails: null });
		assert.ok(rec.messages.flat().includes('|-status|p2a: Snorlax|slp|[from] move: Spore'));
		// turn 7: Snorlax sleeps on their bench by our Spore, and stays asleep there: Sleep Clause stops a second one
		r = at[7];
		assert.deepEqual(mine(r, 'spore').effect, { does: 'puts to sleep', fails: 'Sleep Clause: another of that side is already asleep' });
		assert.deepEqual(mine(r, 'leechseed').effect, { does: 'seeds', fails: 'already seeded' });
		// turn 8: their Safeguard is up (the record): that is what stops it now
		assert.ok(rec.messages.flat().includes('|-sidestart|p2: Opponent|Safeguard'));
		assert.deepEqual(mine(at[8], 'spore').effect, { does: 'puts to sleep', fails: 'Safeguard' });
		assert.equal(N.headline(mine(at[8], 'spore'), 'Nidoking').text, 'fails: Safeguard');
		facts.fails_on = { turn2: say(at[2], 'willowisp', 'Will-O-Wisp', 'Nidoking', 0.93, 'Machamp'), turn7: mine(at[7], 'spore').effect };
	},
	// Our Toxic went into a Swampert that had just used Refresh: the pick was shown bare.
	async cure(rec) {
		const at = await read(rec, assumed());
		const card = (id, seen = [], guesses = []) => ({ id, active: true, fainted: false, seen: seen.map((m) => ({ id: m, name: m })), guesses });
		const rows = (ids) => ids.map((id, i) => ({ kind: 'move', token: `move ${id}`, label: id, id, p: [0.6, 0.3, 0.1][i] }));
		const intent = [{ kind: 'move', id: 'earthquake', label: 'Earthquake', seen: true, p: 1 }];
		const said = (r, ids, c) => annotate({ pick: rows(ids), intent, calc: r, mons: [c] }).pick.map((x) => [x.p, x.cure ? N.cure(x.cure) : null]);
		const has = (line) => rec.messages.flat().includes(line);
		// what would lift each status is the simulator's rule: Refresh and Rest lift a poisoning and a burn, Natural Cure those and sleep
		let r = at[3];
		assert.deepEqual(mine(r, 'toxic').cures, ['refresh', 'rest', 'naturalcure']);
		assert.deepEqual(mine(r, 'willowisp').cures, ['refresh', 'rest', 'naturalcure']);
		assert.equal(mine(r, 'sludgebomb').cures, undefined);
		assert.equal(mine(r, 'haze').cures, undefined);
		// turn 3: Swampert was badly poisoned by our Toxic and cured itself with Refresh (the record). Another Toxic works,
		// and can be cured again: said under it, and under Will-O-Wisp; never under a move that gives no status
		assert.ok(has('|-status|p2a: Swampert|tox') && has('|-curestatus|p2a: Swampert|tox|[msg]'));
		assert.equal(r.them.find((m) => m.active).status, null);
		assert.deepEqual(mine(r, 'toxic').effect, { does: 'badly poisons', fails: null });
		assert.deepEqual(said(r, ['toxic', 'willowisp', 'sludgebomb'], card('swampert', ['earthquake', 'refresh'])),
			[[0.6, 'they have shown Refresh and can cure it'], [0.3, 'they have shown Refresh and can cure it'], [0.1, null]]);
		assert.equal(r.them.find((m) => m.active).natural_cure, undefined, 'a Swampert has no Natural Cure');
		// before it had shown Refresh nothing is said; with the network's belief in it, from 20% up, that belief is said as it is
		assert.deepEqual(said(at[1], ['toxic'], card('swampert')), [[0.6, null]]);
		assert.deepEqual(said(at[1], ['toxic'], card('swampert', [], [{ id: 'refresh', name: 'Refresh', p: 0.23 }])), [[0.6, 'may have Refresh (23%)']]);
		assert.deepEqual(said(at[1], ['toxic'], card('swampert', [], [{ id: 'refresh', name: 'Refresh', p: 0.19 }])), [[0.6, null]]);
		// turn 5: Snorlax has shown Curse only. Turn 6: it took our Toxic and slept it off with Rest (the record): it is
		// asleep, so another status move does nothing to it, and the line that says so stands alone
		assert.deepEqual(said(at[5], ['toxic'], card('snorlax', ['curse'])), [[0.6, null]]);
		assert.ok(has('|-status|p2a: Snorlax|tox') && has('|-status|p2a: Snorlax|slp|[from] move: Rest'));
		r = at[6];
		assert.equal(r.them.find((m) => m.active).status, 'slp');
		let a = annotate({ pick: rows(['toxic']), intent, calc: r, mons: [card('snorlax', ['curse', 'rest'])] }).pick[0];
		assert.equal(a.cure, undefined);
		assert.equal(N.purpose(a, mine(r, 'toxic'), null, 'Snorlax'), 'fails on Snorlax (already asleep)');
		// (awake, the same Snorlax: at turn 5's position with what it has shown since)
		assert.deepEqual(said(at[5], ['toxic'], card('snorlax', ['curse', 'rest'])), [[0.6, 'they have shown Rest and can sleep it off']]);
		// turn 7: Celebi has shown no ability, and its species can have only Natural Cure: certain
		r = at[7];
		assert.ok(!rec.messages.flat().some((ln) => ln.includes('Natural Cure')), 'no line of the record names the ability');
		assert.deepEqual(r.them.find((m) => m.active).ability, { id: 'naturalcure', name: 'Natural Cure', src: 'known' });
		assert.deepEqual(r.them.find((m) => m.active).natural_cure, { sure: true, p: 1 });
		assert.deepEqual(said(r, ['toxic', 'sludgebomb'], card('celebi')), [[0.6, 'Natural Cure: cured when it switches out'], [0.3, null]]);
		// turn 8: Blissey may have Natural Cure or Serene Grace: Smogon's share of the ability, as it is. Our Breloom's
		// Spore: Natural Cure wakes it as it leaves; a Rest it may have is no cure for sleep
		r = at[8];
		const share = sets.species.blissey.abilities.find(([id]) => id === 'naturalcure')[2];
		assert.ok(share >= 0.2 && share < 1);
		assert.deepEqual(r.them.find((m) => m.active).natural_cure, { sure: false, p: share });
		assert.deepEqual(mine(r, 'spore').cures, ['naturalcure']);
		assert.deepEqual(said(r, ['spore', 'leechseed'], card('blissey', ['rest'])), [[0.6, `may have Natural Cure (${share >= 0.995 ? '>99%' : N.pct(share)} of Blissey)`], [0.3, null]]);
		// ... and with their true set entered it is known
		const t = (await read(rec, truth(rec)))[8];
		assert.deepEqual(t.them.find((m) => m.active).natural_cure, { sure: true, p: 1 });
		facts.cure = { turn3: said(at[3], ['toxic'], card('swampert', ['refresh']))[0][1], turn7: said(at[7], ['toxic'], card('celebi'))[0][1], turn8: said(at[8], ['spore'], card('blissey'))[0][1] };
	},
	// A Choice Band they have not shown is only assumed, and two different moves in one stay rule it out: their
	// Aerodactyl uses Substitute, then Double-Edge.
	async band(rec) {
		const more = { aerodactyl: ['substitute', 'doubleedge', 'earthquake', 'rockslide'], snorlax: ['bodyslam', 'rest', 'curse', 'earthquake'] };
		const at = await read(rec, assumed({}, more));
		const cannot = (r) => Object.fromEntries(r.in.find((x) => x.active).moves.map((m) => [m.id, m.cannot ? [m.cannot.why, m.cannot.p] : null]));
		const said = (r) => r.them.find((m) => m.active).said;
		const share = (id) => sets.species[id].items.find(([item]) => item === 'choiceband')?.[2] ?? 0;
		const band = share('aerodactyl');
		assert.ok(band > 0.5 && band < 1, `most Aerodactyl hold a Choice Band by Smogon's usage (${band})`);
		// turn 2: it has used Substitute. IF it holds a Choice Band it can only repeat that: an if, with Smogon's share
		assert.deepEqual(cannot(at[2]), { substitute: null, doubleedge: ['Choice Band', band], earthquake: ['Choice Band', band], rockslide: ['Choice Band', band] });
		assert.deepEqual(said(at[2]).filter((x) => /Choice Band/.test(x)), [`locked into Substitute if it holds a Choice Band (${Math.round(band * 100)}% of Aerodactyl do, by Smogon's usage)`]);
		// turn 3: it has used Double-Edge as well. Two different moves in one stay: no Choice Band, so nothing is locked out
		assert.ok(rec.messages.flat().includes('|move|p2a: Aerodactyl|Double-Edge|p1a: Skarmory'));
		assert.deepEqual(cannot(at[3]), { substitute: null, doubleedge: null, earthquake: null, rockslide: null });
		assert.deepEqual(said(at[3]).filter((x) => /Choice Band/.test(x)), []);
		// turn 4: and so it stays while it is in
		assert.deepEqual(cannot(at[4]), { substitute: null, doubleedge: null, earthquake: null, rockslide: null });
		// turn 6: another Pokemon came in and has used ONE move: its stay is its own, and one move rules nothing out
		const lax = share('snorlax');
		assert.ok(Object.keys(cannot(at[6])).length >= 4);
		assert.deepEqual(cannot(at[6]), Object.fromEntries(Object.keys(cannot(at[6])).map((id) => [id, id === 'bodyslam' || !(lax > 0) ? null : ['Choice Band', lax]])));
		// with the true set entered (no item) nothing was ever locked
		const t = await read(rec, truth(rec));
		assert.deepEqual(cannot(t[2]), { substitute: null, doubleedge: null, earthquake: null, rockslide: null });
		facts.band = { share: band, turn2: said(at[2]), turn3: said(at[3]) };
	},
	// Under a damaging move of ours, whether their active Pokemon has shown, or may
	// have, the move that turns THAT move back.
	async counter(rec) {
		const more = { swampert: ['counter', 'mirrorcoat', 'substitute', 'earthquake'] };
		const at = await read(rec, assumed({}, more));
		const back = (r) => Object.fromEntries(r.out.find((x) => x.active).moves.map((m) => [m.id.replace(/^hiddenpower.*/, 'hiddenpower'), m.back ?? null]));
		const card = (seen = [], guesses = []) => ({ id: 'swampert', species: 'Swampert', active: true, fainted: false, seen: seen.map((m) => ({ id: m, name: m })), guesses });
		const said = (r, c) => Object.fromEntries(annotate({ pick: r.out.find((x) => x.active).moves.map((m, i) => ({ kind: 'move', token: `move ${m.id}`, label: m.id, id: m.id, p: [0.4, 0.3, 0.2, 0.1][i] })),
			intent: [{ kind: 'move', id: 'earthquake', label: 'Earthquake', seen: true, p: 1 }], calc: r, mons: [c] }).pick.map((x) => [x.id.replace(/^hiddenpower.*/, 'hiddenpower'), x.back ? N.back(x.back) : null]));
		const has = (line) => rec.messages.flat().includes(line);
		// turn 1, our Swampert: Earthquake is Physical, Surf Special; Hidden Power is Counter's though this one is Grass
		// (Special); Protect does no damage. Nothing is shown yet: the network's belief decides, from 10% up
		assert.deepEqual(back(at[1]), { earthquake: 'counter', surf: 'mirrorcoat', hiddenpower: 'counter', protect: null });
		assert.equal(mine(at[1], 'hiddenpowergrass').cat, 'Special');
		assert.deepEqual(said(at[1], card()), { earthquake: null, surf: null, hiddenpower: null, protect: null });
		assert.deepEqual(said(at[1], card([], [{ id: 'counter', name: 'Counter', p: 0.23 }, { id: 'mirrorcoat', name: 'Mirror Coat', p: 0.09 }])),
			{ earthquake: 'may have Counter (23%)', surf: null, hiddenpower: 'may have Counter (23%)', protect: null });
		// it used Counter on our Earthquake (the record: 222 of our 404 HP, twice what it took): shown from now on
		assert.ok(has('|move|p1a: Swampert|Earthquake|p2a: Swampert') && has('|move|p2a: Swampert|Counter|p1a: Swampert') && has('|-damage|p1a: Swampert|182/404'));
		// turn 2, the same Pokemon of ours, now with Counter shown
		assert.deepEqual(said(at[2], card(['counter'])), { earthquake: 'they have shown Counter', surf: null, hiddenpower: 'they have shown Counter', protect: null });
		// turn 3, our Gengar: a Ghost is not hit by Counter, so its Sludge Bomb (Physical) and its Hidden Power return
		// nothing; Thunderbolt does nothing to a Ground type; Ice Punch (Special) is Mirror Coat's
		assert.deepEqual(back(at[3]), { sludgebomb: null, thunderbolt: null, hiddenpower: null, icepunch: 'mirrorcoat' });
		assert.equal(mine(at[3], 'thunderbolt').kind, 'immune');
		assert.deepEqual(said(at[3], card(['counter'])), { sludgebomb: null, thunderbolt: null, hiddenpower: null, icepunch: null });
		// turn 4, our Tyranitar: a Dark type is not hit by Mirror Coat, so Crunch (Special in gen 3) returns nothing;
		// Earthquake and Rock Slide are Counter's; Dragon Dance does no damage
		assert.deepEqual(back(at[4]), { crunch: null, earthquake: 'counter', rockslide: 'counter', dragondance: null });
		assert.equal(mine(at[4], 'crunch').cat, 'Special');
		assert.deepEqual(said(at[4], card(['counter'])), { crunch: null, earthquake: 'they have shown Counter', rockslide: 'they have shown Counter', dragondance: null });
		// turn 5: it is behind a Substitute now. A hit the Substitute takes returns nothing, whatever it has shown
		assert.ok(has('|-start|p2a: Swampert|Substitute'));
		assert.ok(mine(at[5], 'earthquake').sub, 'the reading holds its Substitute');
		assert.deepEqual(back(at[5]), { crunch: null, earthquake: null, rockslide: null, dragondance: null });
		assert.deepEqual(said(at[5], card(['counter', 'mirrorcoat'])), { crunch: null, earthquake: null, rockslide: null, dragondance: null });
		facts.counter = { turn1: back(at[1]), turn2: said(at[2], card(['counter'])), turn3: back(at[3]), turn4: back(at[4]), turn5: back(at[5]) };
	},
	// What else stops a move being chosen (a Disable, an Encore, a Choice Band that is assumed or known, Torment), and a
	// Pokemon that has shown Endure against a KO figure.
	async locks(rec) {
		const more = { blissey: ['softboiled', 'seismictoss', 'icebeam', 'toxic'], dugtrio: ['earthquake', 'rockslide', 'aerialace', 'hiddenpower'], heracross: ['endure', 'reversal', 'megahorn', 'rockslide'] };
		const at = await read(rec, assumed({}, more));
		const cannot = (r) => Object.fromEntries(r.in.find((x) => x.active).moves.map((m) => [m.id.replace(/^hiddenpower.*/, 'hiddenpower'), m.cannot ? [m.cannot.why, m.cannot.p] : null]));
		const said = (r) => r.them.find((m) => m.active).said;
		// turn 3: our Disable is on the move Blissey used last (the record names it; the reading does not keep which)
		assert.ok(rec.messages.flat().includes('|-start|p2a: Blissey|Disable|Ice Beam'));
		assert.deepEqual(cannot(at[3]), { icebeam: ['Disable', 1], seismictoss: null, softboiled: null, toxic: null });
		assert.deepEqual(said(at[3]), ['Ice Beam is disabled']);
		// turn 4: the Disable is over, and our Encore holds it to Seismic Toss
		assert.ok(rec.messages.flat().includes('|-end|p2a: Blissey|Disable'));
		assert.deepEqual(cannot(at[4]), { icebeam: ['Encore', 1], seismictoss: null, softboiled: ['Encore', 1], toxic: ['Encore', 1] });
		assert.deepEqual(said(at[4]), ['encored: only Seismic Toss can be chosen']);
		// turn 6: Dugtrio has used Earthquake. Its item was never shown: IF it holds a Choice Band it can only repeat it,
		// and that is said with Smogon's share of the item, never as a fact
		const band = sets.species.dugtrio.items.find(([id]) => id === 'choiceband')[2];
		assert.ok(band > 0.9 && band < 1);
		assert.deepEqual(cannot(at[6]), { earthquake: null, rockslide: ['Choice Band', band], aerialace: ['Choice Band', band], hiddenpower: ['Choice Band', band] });
		assert.deepEqual(said(at[6]), [`locked into Earthquake if it holds a Choice Band (${Math.round(band * 100)}% of Dugtrio do, by Smogon's usage)`]);
		assert.equal(N.mark({ kind: 'cannot', why: 'Choice Band', p: band }), `locked out if it holds a Choice Band (${N.pct(band)} do)`);
		// ... and with the true set entered it is a fact
		const t = await read(rec, truth(rec));
		assert.deepEqual(cannot(t[6]), { earthquake: null, rockslide: ['Choice Band', 1], aerialace: ['Choice Band', 1], hiddenpower: ['Choice Band', 1] });
		assert.deepEqual(said(t[6]), ['locked into Earthquake by its Choice Band']);
		// turn 7: our Torment on top of it: with the band it has nothing left but Struggle
		assert.deepEqual(cannot(t[7]), { earthquake: ['Torment', 1], rockslide: ['Choice Band', 1], aerialace: ['Choice Band', 1], hiddenpower: ['Choice Band', 1] });
		assert.deepEqual(cannot(at[7]).earthquake, ['Torment', 1]);
		assert.ok(said(at[7]).includes('tormented: no move twice in a row'));
		// turn 9: Heracross has shown Endure, which worked (the record: left at 1 HP). Our Drill Peck is a KO by the numbers;
		// the line says Endure stands against it, and that it works half the time after one success
		assert.ok(rec.messages.flat().includes('|-activate|p2a: Heracross|move: Endure'));
		let r = at[9];
		assert.deepEqual(r.protect.theirs, { n: 1, chance: 0.5 });
		assert.equal(N.headline(mine(r, 'drillpeck')).ko, 'KO');
		const card = { id: 'heracross', species: 'Heracross', active: true, fainted: false, seen: [{ id: 'endure', name: 'Endure' }], guesses: [] };
		const rows = [{ kind: 'move', token: 'move drillpeck', label: 'Drill Peck', id: 'drillpeck', p: 0.9 }];
		const intent = [{ kind: 'move', id: 'endure', label: 'Endure', seen: true, p: 0.6 }, { kind: 'move', id: 'reversal', label: 'Reversal', seen: false, p: 0.4 }];
		let a = annotate({ pick: rows, intent, calc: r, mons: [card] });
		assert.deepEqual(a.pick[0].endure, { shown: true, p: 1, chance: 0.5 });
		assert.equal(N.endure(a.pick[0].endure, 'Heracross'), 'not a KO if it uses Endure: Heracross has shown Endure, which leaves it at 1 HP and works 50% now');
		assert.equal(a.intent[0].chance, 0.5, 'and their own Endure row says its chance');
		// it worked again (the record), so on turn 10 it is one in four
		r = at[10];
		assert.deepEqual(r.protect.theirs, { n: 2, chance: 0.25 });
		// one that has not shown it but probably has it (the network's belief) says so with that belief; below a half, nothing
		a = annotate({ pick: rows, intent, calc: at[9], mons: [{ ...card, seen: [], guesses: [{ id: 'endure', name: 'Endure', p: 0.62 }] }] });
		assert.equal(N.endure(a.pick[0].endure, 'Heracross'), 'not a KO if it uses Endure: Heracross probably has Endure (62%), which leaves it at 1 HP and works 50% now');
		assert.equal(annotate({ pick: rows, intent, calc: at[9], mons: [{ ...card, seen: [], guesses: [{ id: 'endure', name: 'Endure', p: 0.3 }] }] }).pick[0].endure, undefined);
		facts.locks = { disable: said(at[3]), encore: said(at[4]), band: said(at[6]), endure: at[9].protect.theirs };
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
