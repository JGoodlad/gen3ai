// The add-on's damage calculation against Showdown itself, exactly.
//   node calc_fuzz.mjs --wasm=READER.wasm --data=DATA_DIR [--seed=1] [--cases=3000] [--showdown=DIR] [--out=FILE]
//
// Each case is a random pair of gen 3 Pokemon in a random state (items, abilities, natures, EVs, IVs, levels, HP, status,
// stat stages, weather, screens, volatiles) and one move. Showdown answers with its own `getDamage` for each of the 16
// rolls, with the crit forced off and on, after the same events its `useMove` / `tryMoveHit` run before the damage step.
// The exported calculation (`ar_damage`, the module the add-on ships) must give the same sixteen numbers twice, the
// same fixed amount, or the same "no damage" verdict. Any difference fails the run; nothing is tolerated.
// The chance to hit and the speed the turn order reads are compared the same way.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadReader } from '../extension/reader.js';

const o = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, '').split('=')));
const here = path.dirname(fileURLToPath(import.meta.url));
const psDir = path.resolve(o.showdown || path.join(here, '../../../../deps/pokemon-showdown'));
const require = createRequire(import.meta.url);
const { Battle } = require(path.join(psDir, 'dist/sim'));
const tables = JSON.parse(fs.readFileSync(path.join(here, '../extension/tables.json')));
const files = Object.fromEntries(tables.reader_data.map((n) => [n, new Uint8Array(fs.readFileSync(path.join(o.data, n)))]));
const calc = (await loadReader(fs.readFileSync(o.wasm), files)).damage;
const data = (n) => JSON.parse(fs.readFileSync(path.join(o.data, n), 'utf8'));

// ------------------------------------------------------------------------------------------------ the dice of the fuzz
let state = (Number(o.seed ?? 1) >>> 0) || 1;
const rnd = () => {           // mulberry32
	state = (state + 0x6D2B79F5) >>> 0;
	let t = state;
	t = Math.imul(t ^ (t >>> 15), t | 1);
	t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
	return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const int = (lo, hi) => lo + Math.floor(rnd() * (hi - lo + 1));
const pick = (a) => a[Math.floor(rnd() * a.length)];
const chance = (p) => rnd() < p;

// ------------------------------------------------------------------------------------------------ the universe
const dex = new Battle({ formatid: 'gen3customgame', seed: [1, 2, 3, 4] }).dex;
const SPECIES = Object.keys(data('gen3_species.json')).filter((id) => {
	const s = dex.species.get(id);
	return s.exists && s.gen <= 3 && !s.forme && id !== 'castform';     // Castform's type follows the weather: covered by `types`
});
const MOVES = Object.keys(data('gen3_moves.json')).filter((id) => dex.moves.get(id).exists && !/^hiddenpower./.test(id));
const ITEMS = Object.keys(data('gen3_items.json')).filter((id) => dex.items.get(id).exists);
// the ones the damage, accuracy or speed rules name: half of all draws
const KEY_ITEMS = ['choiceband', 'softsand', 'hardstone', 'miracleseed', 'blackglasses', 'blackbelt', 'magnet', 'mysticwater', 'sharpbeak', 'poisonbarb',
	'nevermeltice', 'spelltag', 'twistedspoon', 'charcoal', 'dragonfang', 'silkscarf', 'silverpowder', 'metalcoat', 'seaincense', 'laxincense', 'pinkbow',
	'polkadotbow', 'souldew', 'thickclub', 'lightball', 'deepseatooth', 'deepseascale', 'metalpowder', 'scopelens', 'luckypunch', 'stick', 'brightpowder',
	'machobrace', 'quickclaw', 'leftovers'].filter((id) => ITEMS.includes(id));
const KEY_ABILITIES = ['guts', 'hugepower', 'purepower', 'hustle', 'thickfat', 'marvelscale', 'levitate', 'flashfire', 'waterabsorb', 'voltabsorb', 'wonderguard',
	'soundproof', 'damp', 'torrent', 'blaze', 'overgrow', 'swarm', 'plus', 'minus', 'battlearmor', 'shellarmor', 'cloudnine', 'airlock', 'sturdy', 'compoundeyes',
	'sandveil', 'swiftswim', 'chlorophyll', 'intimidate', 'drizzle', 'drought', 'sandstream'];
const KEY_SPECIES = ['pikachu', 'marowak', 'cubone', 'clamperl', 'latios', 'latias', 'ditto', 'chansey', 'farfetchd', 'shedinja', 'kecleon', 'snorlax', 'tyranitar',
	'skarmory', 'blissey', 'gengar', 'swampert', 'salamence', 'metagross', 'zapdos', 'dugtrio', 'heracross', 'medicham', 'azumarill'];
const KEY_MOVES = ['explosion', 'selfdestruct', 'seismictoss', 'nightshade', 'sonicboom', 'dragonrage', 'superfang', 'endeavor', 'psywave', 'fissure', 'horndrill',
	'guillotine', 'sheercold', 'doublekick', 'bonemerang', 'rockblast', 'iciclespear', 'pinmissile', 'return', 'frustration', 'flail', 'reversal', 'lowkick',
	'eruption', 'waterspout', 'spitup', 'facade', 'smellingsalts', 'weatherball', 'solarbeam', 'hiddenpower', 'thunder', 'brickbreak', 'futuresight', 'doomdesire',
	'dreameater', 'snore', 'earthquake', 'surf', 'fireblast', 'thunderbolt', 'icebeam', 'struggle', 'rollout', 'iceball', 'hypervoice', 'knockoff', 'stomp',
	'extrasensory', 'revenge', 'pursuit', 'furycutter', 'focuspunch', 'fakeout', 'slash', 'crosschop', 'aeroblast'];
const NATURES = Object.keys(data('gen3_natures.json'));
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];
const WEATHER = ['raindance', 'sunnyday', 'sandstorm', 'hail'];
const NOT_CALCULATED = new Set(['counter', 'mirrorcoat', 'bide', 'magnitude', 'present', 'triplekick', 'beatup']);
const id = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '');

function randomMon(focus) {
	const species = chance(0.4) ? pick(KEY_SPECIES) : pick(SPECIES);
	const sp = dex.species.get(species);
	const own = Object.values(sp.abilities).map(id);
	const level = chance(0.75) ? 100 : int(1, 100);
	const evs = chance(0.3) ? [0, 0, 0, 0, 0, 0] : STATS.map(() => pick([0, 4, 252, 252, int(0, 63) * 4]));
	const ivs = chance(0.5) ? null : STATS.map(() => int(0, 31));
	const m = {
		species, level, nature: pick(NATURES), evs, ivs,
		item: chance(0.25) ? '' : chance(0.6) ? pick(KEY_ITEMS) : pick(ITEMS),
		ability: chance(0.45) ? pick(own) : chance(0.8) ? pick(KEY_ABILITIES) : '',
		status: chance(0.35) ? pick(['brn', 'par', 'psn', 'tox', 'slp', 'frz']) : '',
		boosts: Object.fromEntries(BOOSTS.map((b) => [b, chance(focus ? 0.25 : 0.12) ? int(-6, 6) : 0])),
		hpFrac: chance(0.5) ? 1 : chance(0.4) ? rnd() / 3 : rnd(),
		happiness: chance(0.6) ? 255 : int(0, 255),
		volatiles: ['charge', 'minimize', 'foresight', 'focusenergy', 'mudsport', 'watersport', 'defensecurl'].filter(() => chance(0.06)),
		stockpile: chance(0.15) ? int(1, 3) : 0,
	};
	if (m.ability === 'flashfire' && chance(0.5)) m.volatiles.push('flashfire');
	return m;
}

function randomCase() {
	const c = {
		a: randomMon(true), d: randomMon(true),
		move: chance(0.45) ? pick(KEY_MOVES) : pick(MOVES),
		weather: chance(0.4) ? pick(WEATHER) : '',
		reflect: chance(0.2), lightScreen: chance(0.2),
	};
	// steer some cases onto the rules that are rare by chance
	if (chance(0.08)) {
		c.a.item = pick(['thickclub', 'lightball', 'deepseatooth', 'souldew', 'luckypunch', 'stick']);
		c.a.species = { thickclub: 'marowak', lightball: 'pikachu', deepseatooth: 'clamperl', souldew: 'latios', luckypunch: 'chansey', stick: 'farfetchd' }[c.a.item];
	}
	if (chance(0.06)) {
		c.d.item = pick(['deepseascale', 'souldew', 'metalpowder']);
		c.d.species = { deepseascale: 'clamperl', souldew: 'latias', metalpowder: 'ditto' }[c.d.item];
	}
	return c;
}

// ------------------------------------------------------------------------------------------------ Showdown's side
const setOf = (m, name) => ({
	name, species: m.species, item: m.item, ability: m.ability || 'noability', moves: ['tackle'], nature: m.nature, level: m.level, happiness: m.happiness,
	evs: Object.fromEntries(STATS.map((s, i) => [s, m.evs[i]])), ivs: Object.fromEntries(STATS.map((s, i) => [s, m.ivs ? m.ivs[i] : 31])),
});

function stage(c) {
	const battle = new Battle({ formatid: 'gen3customgame', seed: [int(0, 65535), int(0, 65535), int(0, 65535), int(0, 65535)] });
	battle.setPlayer('p1', { name: 'A', team: [setOf(c.a, 'Att')] });
	battle.setPlayer('p2', { name: 'B', team: [setOf(c.d, 'Def')] });
	const [att, def] = [battle.p1.active[0], battle.p2.active[0]];
	if (!att || !def || !att.isActive || !def.isActive) throw new Error('the battle did not start');
	battle.field.clearWeather();
	if (c.weather) {
		battle.field.weather = c.weather;
		battle.field.weatherState = battle.initEffectState({ id: c.weather, duration: 5 });
	}
	if (c.reflect) battle.p2.addSideCondition('reflect', att);
	if (c.lightScreen) battle.p2.addSideCondition('lightscreen', att);
	for (const [p, m, other] of [[att, c.a, def], [def, c.d, att]]) {
		for (const b of BOOSTS) p.boosts[b] = m.boosts[b];
		p.hp = Math.max(1, Math.round(p.maxhp * m.hpFrac));
		p.status = '';
		if (m.status) {
			p.status = m.status;
			p.statusState = battle.initEffectState({ id: m.status, target: p, stage: 1, time: 3, startTime: 3 });
		}
		for (const v of m.volatiles) p.addVolatile(v, other);
		for (let i = 0; i < m.stockpile; i++) p.addVolatile('stockpile');
	}
	return { battle, att, def };
}

/** The Pokemon as the calculation is told it. The stats are computed on its side from the set, except Shedinja-like
 *  cases where Showdown's own answer is passed to pin the comparison on the damage alone (every 7th case). */
function monOf(p, m, explicit) {
	const species = dex.species.get(m.species);
	const types = p.getTypes();
	const q = {
		species: m.species, level: m.level, item: p.item, ability: p.ability === 'noability' ? '' : p.ability, status: p.status, hp: p.hp,
		boosts: BOOSTS.map((b) => p.boosts[b]), happiness: m.happiness, stockpile: p.volatiles.stockpile?.layers || 0,
		volatiles: Object.keys(p.volatiles).filter((v) => ['flashfire', 'charge', 'minimize', 'foresight', 'focusenergy', 'mudsport', 'watersport', 'defensecurl'].includes(v)),
	};
	if (explicit) q.stats = [p.maxhp, ...STATS.slice(1).map((s) => p.storedStats[s])];
	else Object.assign(q, { nature: m.nature, evs: m.evs });
	if (m.ivs) q.ivs = m.ivs;
	if (explicit && m.ivs === null) q.ivs = [31, 31, 31, 31, 31, 31];
	if (types.join() !== species.types.join()) q.types = types;
	return q;
}

/** The move after the events `useMove` runs before anything else. */
function activeMove(battle, att, def, moveId) {
	let move = battle.dex.getActiveMove(moveId);
	battle.setActiveMove(move, att, def);
	battle.singleEvent('ModifyMove', move, null, att, def, move, move);
	move = battle.runEvent('ModifyMove', att, def, move, move);
	if (move.ignoreImmunity === undefined) move.ignoreImmunity = (move.category === 'Status');
	return move;
}

/** `tryMoveHit`'s gates before the damage step: why the move does no damage, or null. */
function gate(battle, att, def, move) {
	if (move.selfdestruct && (!battle.singleEvent('TryMove', move, null, att, def, move) || !battle.runEvent('TryMove', att, def, move))) return 'TryMove';
	if (!battle.singleEvent('Try', move, null, att, def, move)) return 'Try';
	let immune = !def.runImmunity(move);
	if (!immune && battle.singleEvent('TryImmunity', move, {}, def, att, move) === false) immune = true;
	if (move.ohko && !(att.level >= def.level && (move.ohko === true || !def.hasType(move.ohko)))) return 'ohko level';
	if (!battle.runEvent('TryHit', def, att, move)) return 'TryHit';
	if (immune) return 'immune';
	if (battle.singleEvent('TryHit', move, {}, def, att, move) === false) return 'move TryHit';      // `moveHit`'s own first step (Brick Break)
	return null;
}

/** `tryMoveHit`'s accuracy, up to the one roll: percent, or null for a move that cannot miss. */
function accuracyOf(battle, att, def, move) {
	const table = [1, 4 / 3, 5 / 3, 2, 7 / 3, 8 / 3, 3];
	let accuracy = move.accuracy;
	if (accuracy !== true) {
		let boost = battle.clampIntRange(battle.runEvent('ModifyBoost', att, null, null, { ...att.boosts }).accuracy, -6, 6);
		if (boost > 0) accuracy *= table[boost];
		else accuracy /= table[-boost];
		boost = battle.clampIntRange(battle.runEvent('ModifyBoost', def, null, null, { ...def.boosts }).evasion, -6, 6);
		if (boost > 0) accuracy /= table[boost];
		else if (boost < 0) accuracy *= table[-boost];
	}
	if (move.ohko) accuracy = 30 + (att.level - def.level);
	else accuracy = battle.runEvent('ModifyAccuracy', def, att, move, accuracy);
	if (!move.alwaysHit) accuracy = battle.runEvent('Accuracy', def, att, move, accuracy);
	return accuracy === true ? null : Math.min(100, Math.max(0, Math.ceil(accuracy)));    // P(random(100) < accuracy)
}

function showdown(c) {
	const { battle, att, def } = stage(c);
	battle.quickClawRoll = false;                 // the item's one-turn-in-five is stated beside the speed, not in it
	const out = { a: monOf(att, c.a, c.explicit), d: monOf(def, c.d, c.explicit), speed: [att.getActionSpeed(), def.getActionSpeed()] };
	const moveId = c.move;
	// a Hidden Power whose IVs are not told (all 31) is asked by its type's own id, at the usual power
	out.moveSent = moveId === 'hiddenpower' && c.a.ivs === null ? 'hiddenpowerdark' : moveId;
	if (NOT_CALCULATED.has(moveId)) return out;   // its power is drawn, or it answers a hit: nothing to compare
	const future = moveId === 'futuresight' || moveId === 'doomdesire';
	const move = activeMove(battle, att, def, moveId);
	const dealsDamage = move.basePower || move.basePowerCallback || move.damage || move.damageCallback || move.ohko;
	if (!dealsDamage) return { ...out, kind: 'status' };
	if (!future) {
		out.acc = accuracyOf(battle, att, def, move);
		const why = gate(battle, att, def, move);
		if (why) return { ...out, kind: 'none', why };
	}
	const run = (roll, crit) => {
		let m;
		if (future) {
			const d = battle.dex.moves.get(moveId);
			m = { name: d.name, basePower: d.basePower, category: d.category, flags: { metronome: 1, futuremove: 1 }, willCrit: false, type: '???' };
		} else {
		}
		for (const v of ['furycutter', 'rollout', 'iceball']) delete att.volatiles[v];      // each call is the move's first use
		battle.random = (a, b) => (a === 16 && b === undefined ? roll : a === 50 && b === 151 ? 50 + roll : (() => {
			throw new Error(`an unexpected draw random(${a}, ${b})`);
		})());
		if (!future) {
			m = activeMove(battle, att, def, moveId);
			m.willCrit = crit;
		}
		return battle.actions.getDamage(att, def, m, true);
	};
	if (move.ohko) return { ...out, kind: 'ohko' };
	if (moveId === 'psywave') return { ...out, kind: 'fixed_range', amounts: Array.from({ length: 101 }, (_, i) => Math.max(1, Math.floor(run(i, false)))) };
	if (move.damage || move.damageCallback) return { ...out, kind: 'fixed', damage: run(0, false) };
	const rolls = Array.from({ length: 16 }, (_, r) => run(r, false));
	if (rolls.some((x) => typeof x !== 'number')) return { ...out, kind: 'none', why: `getDamage gave ${rolls[0]}` };
	const critRolls = future ? null : Array.from({ length: 16 }, (_, r) => run(r, true));
	return { ...out, kind: 'damage', rolls, critRolls };
}

// ------------------------------------------------------------------------------------------------ the comparison
const N = Number(o.cases ?? 3000);
const seen = {};
const count = (k) => {
	seen[k] = (seen[k] || 0) + 1;
};
const bad = [];
let compared = 0;
for (let i = 0; i < N; i++) {
	const c = randomCase();
	c.explicit = i % 7 === 6;
	let want;
	try {
		want = showdown(c);
	} catch (e) {
		bad.push({ i, c, error: `Showdown: ${e.message}` });
		continue;
	}
	const question = { attacker: want.a, defender: want.d, move: want.moveSent, field: { weather: c.weather, reflect: c.reflect, light_screen: c.lightScreen } };
	let got;
	try {
		got = await calc(question);
	} catch (e) {
		bad.push({ i, question, error: `the calculation refused: ${e.message}` });
		continue;
	}
	const fail = (what) => bad.push({ i, what, question, want: { ...want, a: undefined, d: undefined }, got });
	if (got.speed[0] !== want.speed[0] || got.speed[1] !== want.speed[1]) fail('speed');
	if (NOT_CALCULATED.has(c.move)) {
		if (got.kind !== 'not_calculated') fail('a move outside the calculation must say so');
		count('not calculated (declared)');
		continue;
	}
	if (got.kind === 'not_calculated') {
		fail(`not calculated: ${got.why}`);
		continue;
	}
	compared++;
	if (want.kind === 'status') {
		if (got.kind !== 'status') fail('a status move');
		count('status move');
		continue;
	}
	if (want.kind === 'none') {
		if (got.kind !== 'immune' && got.kind !== 'fails') fail(`Showdown: no damage (${want.why})`);
		count(`no damage: ${want.why}`);
		continue;
	}
	if (want.acc !== undefined && want.acc !== got.acc) fail('accuracy');
	if (got.kind !== want.kind) {
		fail('kind');
		continue;
	}
	count(want.kind);
	if (want.kind === 'fixed' && got.damage !== want.damage) fail('fixed damage');
	if (want.kind === 'fixed_range' && got.amounts.join() !== want.amounts.join()) fail('Psywave');
	if (want.kind !== 'damage') continue;
	if (got.rolls.join() !== want.rolls.join()) fail('rolls');
	if (want.critRolls) {
		// a target that cannot be crit (Battle Armor): Showdown's forced crit is cancelled, and we say "never"
		const expect = got.crit_rolls ?? got.rolls;
		if (expect.join() !== want.critRolls.join()) fail('crit rolls');
		if (got.crit_rolls) count('crit compared');
	} else if (got.crit_rolls) fail('a move that cannot crit');
	const m = dex.moves.get(c.move);
	for (const [tag, on] of [['item on the attacker', !!want.a.item], ['ability on the attacker', !!want.a.ability], ['weather', !!c.weather], ['screen', c.reflect || c.lightScreen],
		['stages', want.a.boosts.slice(0, 4).some(Boolean) || want.d.boosts.slice(0, 4).some(Boolean)], ['multi-hit', !!m.multihit], ['variable power', !!m.basePowerCallback],
		['Explosion', !!m.selfdestruct], ['Hidden Power', c.move === 'hiddenpower'], ['not very effective', got.eff < 1], ['super effective', got.eff > 1],
		['status on the attacker', !!want.a.status], ['levels below 100', want.a.level < 100 || want.d.level < 100]]) if (on) count(`  with ${tag}`);
}
const report = { seed: Number(o.seed ?? 1), cases: N, compared, failed: bad.length, seen: Object.fromEntries(Object.entries(seen).sort()) };
console.log(JSON.stringify(report, null, 1));
for (const b of bad.slice(0, Number(o.show ?? 8))) console.log(JSON.stringify(b));
if (o.out) fs.writeFileSync(o.out, JSON.stringify({ ...report, bad }, null, 1));
process.exit(bad.length ? 1 : 0);
