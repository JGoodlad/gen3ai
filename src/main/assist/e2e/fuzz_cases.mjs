// What the two checks of the damage numbers against Showdown share (`calc_fuzz.mjs`: against its `getDamage`;
// `hit_fuzz.mjs`: against a whole hit played in its simulator): the command line, the exported calculation, the seeded
// dice, the universe of gen 3 Pokemon, moves, items and abilities, a random pair in a random state, the same pair set up
// in a Showdown battle, and that Pokemon as the calculation is told it.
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
	'sandveil', 'swiftswim', 'chlorophyll', 'intimidate', 'drizzle', 'drought', 'sandstream',
	// the ones that stop a move that does no damage from doing what it is for (`rules.rs`)
	'limber', 'insomnia', 'vitalspirit', 'immunity', 'waterveil', 'magmaarmor', 'owntempo', 'oblivious', 'clearbody', 'whitesmoke', 'hypercutter', 'keeneye', 'suctioncups', 'synchronize',
	'naturalcure', 'lightningrod', 'shielddust', 'innerfocus', 'stickyhold'];
const KEY_SPECIES = ['pikachu', 'marowak', 'cubone', 'clamperl', 'latios', 'latias', 'ditto', 'chansey', 'farfetchd', 'shedinja', 'kecleon', 'snorlax', 'tyranitar',
	'skarmory', 'blissey', 'gengar', 'swampert', 'salamence', 'metagross', 'zapdos', 'dugtrio', 'heracross', 'medicham', 'azumarill'];
const KEY_MOVES = ['explosion', 'selfdestruct', 'seismictoss', 'nightshade', 'sonicboom', 'dragonrage', 'superfang', 'endeavor', 'psywave', 'fissure', 'horndrill',
	'guillotine', 'sheercold', 'doublekick', 'bonemerang', 'rockblast', 'iciclespear', 'pinmissile', 'return', 'frustration', 'flail', 'reversal', 'lowkick',
	'eruption', 'waterspout', 'spitup', 'facade', 'smellingsalts', 'weatherball', 'solarbeam', 'hiddenpower', 'thunder', 'brickbreak', 'futuresight', 'doomdesire',
	'dreameater', 'snore', 'earthquake', 'surf', 'fireblast', 'thunderbolt', 'icebeam', 'struggle', 'rollout', 'iceball', 'hypervoice', 'knockoff', 'stomp',
	'extrasensory', 'revenge', 'pursuit', 'furycutter', 'focuspunch', 'fakeout', 'slash', 'crosschop', 'aeroblast'];
/** The moves that do no damage and whose effect on their target the calculation answers for (`rules.rs` `effect`). */
const EFFECT_MOVES = ['thunderwave', 'stunspore', 'glare', 'toxic', 'poisonpowder', 'poisongas', 'willowisp', 'spore', 'sleeppowder', 'hypnosis', 'sing', 'lovelykiss', 'grasswhistle',
	'confuseray', 'supersonic', 'sweetkiss', 'teeterdance', 'attract', 'leechseed', 'yawn', 'roar', 'whirlwind', 'taunt', 'torment', 'charm', 'cottonspore', 'faketears', 'featherdance', 'flash',
	'growl', 'kinesis', 'leer', 'metalsound', 'sandattack', 'scaryface', 'screech', 'smokescreen', 'stringshot', 'sweetscent', 'tailwhip', 'tickle'];
/** The temporary states such a move asks about (`wire.rs` `VOLS`); the ones a fuzz case can put on a Pokemon by itself. */
const EFFECT_VOLATILES = ['confusion', 'leechseed', 'taunt', 'attract', 'torment', 'yawn', 'ingrain'];
const NATURES = Object.keys(data('gen3_natures.json'));
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];
const WEATHER = ['raindance', 'sunnyday', 'sandstorm', 'hail'];
const NOT_CALCULATED = new Set(['counter', 'mirrorcoat', 'bide', 'magnitude', 'present', 'triplekick', 'beatup']);
const id = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '');

const CANNOT_HAVE = { limber: ['par'], insomnia: ['slp'], vitalspirit: ['slp'], immunity: ['psn', 'tox'], waterveil: ['brn'], magmaarmor: ['frz'] };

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
		// (drawn apart and added after everything else: `stage`)
		more: EFFECT_VOLATILES.filter(() => chance(0.07)),
		stockpile: chance(0.15) ? int(1, 3) : 0,
	};
	if (m.ability === 'flashfire' && chance(0.5)) m.volatiles.push('flashfire');
	// (a status its own ability rules out cannot be there: the simulator would cure it at its first look, in the middle of
	// a multi-hit move, which is no state a battle can be in)
	if ((CANNOT_HAVE[m.ability] || []).includes(m.status)) m.status = '';
	return m;
}

/** `effects`: steer a fifth of the cases onto the moves that do no damage (the whole-hit check asks for it; the check
 *  against `getDamage` has nothing to compare them with). */
function randomCase(effects = false) {
	const c = {
		a: randomMon(true), d: randomMon(true),
		move: chance(0.45) ? pick(KEY_MOVES) : pick(MOVES),
		weather: chance(0.4) ? pick(WEATHER) : '',
		reflect: chance(0.2), lightScreen: chance(0.2),
	};
	// a fifth of all cases: a move that does no damage, into a target that may or may not let it do what it is for
	if (effects && chance(0.2)) {
		c.move = pick(EFFECT_MOVES);
		c.safeguard = chance(0.12);
		c.mist = chance(0.12);
		if (chance(0.5)) c.d.status = chance(0.3) ? pick(['brn', 'par', 'psn', 'tox', 'slp', 'frz']) : '';
		if (chance(0.3)) c.d.ability = pick(['limber', 'insomnia', 'vitalspirit', 'immunity', 'waterveil', 'owntempo', 'oblivious', 'clearbody', 'whitesmoke', 'hypercutter', 'keeneye', 'suctioncups', 'soundproof',
			'flashfire', 'voltabsorb', 'wonderguard', 'levitate', 'lightningrod', 'shielddust', 'synchronize']);
		if ((CANNOT_HAVE[c.d.ability] || []).includes(c.d.status)) c.d.status = '';
	}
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
	if (c.safeguard) battle.p2.addSideCondition('safeguard', att);
	if (c.mist) battle.p2.addSideCondition('mist', att);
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
		// (set directly: whether the state can be GIVEN here is not the question, only what a move then meets)
		for (const v of m.more || []) if (!p.volatiles[v]) p.volatiles[v] = battle.initEffectState({ id: v, target: p, source: other, duration: 3, time: 3 });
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
		volatiles: Object.keys(p.volatiles).filter((v) => ['flashfire', 'charge', 'minimize', 'foresight', 'focusenergy', 'mudsport', 'watersport', 'defensecurl', ...EFFECT_VOLATILES].includes(v)),
		gender: p.gender,
	};
	if (explicit) q.stats = [p.maxhp, ...STATS.slice(1).map((s) => p.storedStats[s])];
	else Object.assign(q, { nature: m.nature, evs: m.evs });
	if (m.ivs) q.ivs = m.ivs;
	if (explicit && m.ivs === null) q.ivs = [31, 31, 31, 31, 31, 31];
	if (types.join() !== species.types.join()) q.types = types;
	return q;
}


export { o, Battle, calc, dex, rnd, int, pick, chance, id, MOVES, KEY_MOVES, KEY_ITEMS, ITEMS, STATS, BOOSTS, NOT_CALCULATED, EFFECT_MOVES, randomMon, randomCase, stage, monOf };
