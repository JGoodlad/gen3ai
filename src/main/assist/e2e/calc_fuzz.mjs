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
import { o, calc, dex, int, NOT_CALCULATED, randomCase, stage, monOf } from './fuzz_cases.mjs';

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
		// the one state the calculation declares outside itself: a multi-hit move into Color Change (its type changes between hits)
		if (/^Color Change/.test(got.why) && dex.moves.get(c.move).multihit && want.d.ability === 'colorchange') count('not calculated (declared): Color Change');
		else fail(`not calculated: ${got.why}`);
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
