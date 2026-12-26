// The add-on's damage numbers against a WHOLE HIT played in Showdown's simulator, exactly.
//   node hit_fuzz.mjs --wasm=READER.wasm --data=DATA_DIR [--seed=1] [--cases=2000] [--showdown=DIR] [--out=FILE]
//
// `calc_fuzz.mjs` compares the damage with Showdown's `getDamage`, which knows nothing of what stands between a move and
// its target. Here the move is USED in the simulator (`useMove`: the accuracy roll, every `TryHit`, a Substitute, the
// immunities, each hit of a multi-hit move, False Swipe), with every die named: the damage roll, whether each hit is a
// crit, and how many hits a 2-to-5 move makes. The calculation is asked for the same dice (`force`), and must say where
// the target ends: its HP and what is left of its Substitute, to the point. A status move must say whether a
// Substitute stops it, and, for the moves `rules.rs` answers for (a major status, confusion, Leech Seed, Attract, Yawn,
// the stat drops, Roar and Whirlwind, Taunt, Torment), whether it does what it is for to THIS target: the move is used
// with its hit forced, and "it works" must be exactly "the target's status, temporary states or stat stages changed".
// Nothing is tolerated; cases the calculation declares outside itself are counted and skipped.
import fs from 'node:fs';
import { o, calc, dex, int, pick, chance, NOT_CALCULATED, EFFECT_MOVES, randomCase, stage, monOf } from './fuzz_cases.mjs';

const N = Number(o.cases ?? 2000);
const AWAY = new Set(['futuresight', 'doomdesire']);          // the damage lands two turns later: not a hit to play now
const seen = {};
const count = (k) => {
	seen[k] = (seen[k] || 0) + 1;
};
const bad = [];

/** One use of the move in the simulator with the dice named. -> where the target ends, and what the log said. */
function play(c, force, withSub) {
	const { battle, att, def } = stage(c);
	battle.quickClawRoll = false;
	if (withSub && c.sub) {
		def.addVolatile('substitute', def);
		def.volatiles.substitute.hp = Math.max(1, Math.round(c.sub * Math.floor(def.maxhp / 4)));
	}
	const moveId = c.move;
	if (dex.moves.get(moveId).flags.charge) att.addVolatile(moveId, def);      // its charging turn is behind it
	// what a move that does no damage can change about its target: its status, its temporary states, its stat stages
	// (a Flash Fire that absorbs a Will-O-Wisp starts its own boost: that is the move NOT doing what it is for)
	const state = () => JSON.stringify([def.status, Object.keys(def.volatiles).filter((v) => v !== 'flashfire').sort(), def.boosts]);
	const before = { hp: def.hp, sub: def.volatiles.substitute?.hp ?? 0, a: monOf(att, c.a, c.explicit), d: monOf(def, c.d, c.explicit), maxhp: def.maxhp, state: state() };
	battle.random = (a, b) => (a === 16 && b === undefined ? force.roll : a === 50 && b === 151 ? 50 + force.roll : 0);
	battle.randomChance = (num, den) => (den === 100 ? true : force.crit);        // every move hits; a crit is as named
	battle.sample = (list) => (list.length === 8 && list[0] === 2 && list[7] === 5 ? force.hits : list[0]);
	const at = battle.log.length;
	// (a sleeping Pokemon uses a move only through Sleep Talk: played as Sleep Talk plays it)
	battle.actions.useMove(moveId, att, att.status === 'slp' ? { target: def, sourceEffect: dex.moves.get('sleeptalk') } : { target: def });
	const log = battle.log.slice(at);
	return { before, hp: def.hp, sub: def.volatiles.substitute?.hp ?? 0, log, userDown: att.hp <= 0, userStopped: att.status !== before.a.status, changed: state() !== before.state };
}

let compared = 0;
for (let i = 0; i < N; i++) {
	const c = randomCase(true);
	c.explicit = i % 7 === 6;
	// what would change the target's HP beside the hit itself is left out: berries, and a Focus Band's chance to hang on
	for (const m of [c.a, c.d]) if (dex.items.get(m.item).isBerry || ['focusband', 'berryjuice'].includes(m.item)) m.item = 'leftovers';
	c.sub = chance(0.5) ? (chance(0.35) ? 1 : int(2, 100) / 100) : 0;        // a Substitute, whole or part worn
	const force = { roll: pick([0, 15, int(0, 15)]), crit: chance(0.25), hits: int(2, 5) };
	if (NOT_CALCULATED.has(c.move) || AWAY.has(c.move)) {
		count('outside the calculation (declared)');
		continue;
	}
	let sim;
	let bare;
	try {
		sim = play(c, force, true);
		bare = c.sub ? play(c, force, false) : sim;
	} catch (e) {
		bad.push({ i, c, error: `Showdown: ${e.message}` });
		continue;
	}
	const moveSent = c.move === 'hiddenpower' && c.a.ivs === null ? 'hiddenpowerdark' : c.move;
	const question = { attacker: sim.before.a, defender: { ...sim.before.d, substitute: sim.before.sub || undefined }, move: moveSent,
		// (`alone`: a fuzz case's Pokemon has no one behind it, which is what stops a Roar)
		field: { weather: c.weather, reflect: c.reflect, light_screen: c.lightScreen, safeguard: !!c.safeguard, mist: !!c.mist, alone: true }, force };
	let got;
	try {
		got = await calc(question);
	} catch (e) {
		bad.push({ i, question, error: `the calculation refused: ${e.message}` });
		continue;
	}
	const fail = (what) => bad.push({ i, what, question, sim: { hp: sim.hp, sub: sim.sub, before: { hp: sim.before.hp, sub: sim.before.sub }, log: sim.log.slice(0, 12) }, got });
	if (got.kind === 'not_calculated') {
		// the one state the calculation declares outside itself: a multi-hit move into Color Change (its type changes between hits)
		if (/^Color Change/.test(got.why) && dex.moves.get(c.move).multihit && sim.before.d.ability === 'colorchange') count('outside the calculation (declared): Color Change');
		else fail(`not calculated: ${got.why}`);
		continue;
	}
	compared++;
	const failed = (r) => r.log.some((ln) => /^\|-fail\|p1a: Att/.test(ln));
	const nothing = (r) => failed(r) || r.log.some((ln) => /^\|-immune\|p2a: Def/.test(ln));       // it would do nothing with no Substitute either
	if (got.kind === 'status' || got.kind === 'blocked') {
		// what the move is for: "it works on this target" against what the simulator then did to the target
		if (EFFECT_MOVES.includes(c.move)) {
			if (!got.effect) fail('a move the calculation answers for came back with no effect');
			else if ((got.effect.fails === null) !== sim.changed) fail(`what it is for: the calculation says ${got.effect.fails === null ? 'it works' : `it fails (${got.effect.fails})`}, the simulator ${sim.changed ? 'changed' : 'did not change'} the target`);
			else count(got.effect.fails === null ? 'a move that does no damage: it does what it is for' : `a move that does no damage: fails (${got.effect.fails.replace(/^already .*/, 'already has it').replace(/^(Fire|Poison|Ground|Ghost|Grass).*/, 'its type')})`);
		} else if (got.effect) fail('an effect claimed for a move outside the list the check covers');
		// a move that does no damage by itself: only whether the Substitute stops it is promised
		if (!sim.before.sub) {
			if (got.kind === 'blocked') fail('blocked, with no Substitute');
			count('status move, no Substitute');
		} else if (nothing(bare)) count('status move that does nothing anyway');
		else {
			if ((got.kind === 'blocked') !== failed(sim)) fail(`a status move into a Substitute: Showdown ${failed(sim) ? 'stops it' : 'lets it through'}`);
			count(got.kind === 'blocked' ? 'status move stopped by the Substitute' : 'status move past the Substitute');
		}
		continue;
	}
	if (sim.userDown && dex.moves.get(c.move).multihit && !dex.moves.get(c.move).selfdestruct) {
		count('the user fainted between hits (not compared)');
		continue;
	}
	// (the target's Effect Spore, Static, Flame Body or Poison Point caught the user between two hits, and a user put to
	// sleep stops there: the figures are "given that every use lands in full", and this check forces every such chance)
	if (sim.userStopped && dex.moves.get(c.move).multihit) {
		count('the user was given a status between hits (not compared)');
		continue;
	}
	// (Showdown takes a Psywave's UNROUNDED amount off a Substitute, so one from below level 100 leaves it a fraction of an
	// HP, which no real battle shows. The calculation keeps whole HP; where the simulator holds a fraction the two must be
	// within one HP of each other, and agree on whether it broke. Everywhere else: equal.)
	// (and an absorbed move heals its target: "no effect" promises only that it loses nothing)
	const healed = got.kind === 'immune' && sim.hp > sim.before.hp && sim.sub === sim.before.sub;
	if (healed) count('  with an absorbed move that healed its target');
	else if (got.result.hp !== sim.hp || (Number.isInteger(sim.sub) ? got.result.sub !== sim.sub : Math.abs(got.result.sub - sim.sub) >= 1 || !got.result.sub)) {
		fail('where the target ends');
		continue;
	}
	const m = dex.moves.get(c.move);
	count(got.kind);
	for (const [tag, on] of [['a Substitute up', !!sim.before.sub], ['the Substitute broken', !!sim.before.sub && sim.sub === 0 && got.through_sub], ['the Substitute held', !!sim.before.sub && sim.sub > 0 && sim.sub < sim.before.sub],
		['a Substitute passed (immune, failed or bypassed)', !!sim.before.sub && sim.sub === sim.before.sub], ['a multi-hit move through a Substitute', !!sim.before.sub && !!m.multihit && got.through_sub],
		['hits after the Substitute broke', !!sim.before.sub && !!m.multihit && sim.sub === 0 && sim.hp < sim.before.hp], ['a fixed amount into a Substitute', !!sim.before.sub && got.kind === 'fixed' && got.through_sub],
		['a one-hit KO into a Substitute', !!sim.before.sub && got.kind === 'ohko' && got.through_sub], ['a fraction of an HP left on a Substitute (Psywave)', !Number.isInteger(sim.sub)], ['a KO', sim.hp === 0], ['a crit', force.crit && got.kind === 'damage' && !!got.crit_rolls],
		['a multi-hit move', !!m.multihit], ['False Swipe at the last HP', c.move === 'falseswipe' && sim.hp === 1], ['Explosion', !!m.selfdestruct], ['no damage at all', sim.hp === sim.before.hp && sim.sub === sim.before.sub]]) if (on) count(`  with ${tag}`);
}
const report = { seed: Number(o.seed ?? 1), cases: N, compared, failed: bad.length, seen: Object.fromEntries(Object.entries(seen).sort()) };
console.log(JSON.stringify(report, null, 1));
for (const b of bad.slice(0, Number(o.show ?? 8))) console.log(JSON.stringify(b));
if (o.out) fs.writeFileSync(o.out, JSON.stringify({ ...report, bad }, null, 1));
process.exit(bad.length ? 1 : 0);
