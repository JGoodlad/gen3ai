// One decision's advice as it is shown: the network's picks and its read of the opponent, in the order drawn, each with
// what the rules say about it. Made ONCE, by the core, when the network has answered; the panel, the saved game and
// the marks on Showdown's own buttons all read this one object and never work any of it out again.
//
// The rules themselves are not here: they are the simulator's, answered by `reader_wasm` (`rules.rs`, `board.rs`) beside
// the damage numbers. This file only puts their answers on the rows.
//
// THE NETWORK'S PERCENTAGES ARE NEVER CHANGED. An option that cannot happen is taken out and the share the network gave
// it is stated; one that probably cannot is marked and moved below the ones that can. Nothing is renormalised.

import './numbers.js';

const sameMove = (a, b) => a === b || (a.startsWith('hiddenpower') && b.startsWith('hiddenpower'));
/** A switch the network expects at least this often is said beside a pick it changes the meaning of. */
export const EXPECT_SWITCH = 0.5;
/** A move the network gives at least this much is one their Pokemon "probably has". */
export const PROBABLY_HAS = 0.5;

/** What "Their sets" shows of a Pokemon's unshown moves (`numbers.js` `believed`): the ladder set table's answer
 *  where it applies, else the network's belief. Every line below about a move they have not shown reads this. */
const believed = (card) => globalThis.Gen3Numbers.believed(card);
const guessOf = (card, id) => believed(card).guesses.find((m) => m.id === id)?.p ?? 0;

/** A move in "What they will do" to which the ladder table gives less than this on the set shown is marked "rare on
 *  this set (3%)"; the row, its place and the network's figure stay as they are. */
export const RARE_ON_SET = 0.05;

/** A cure their Pokemon has not shown is said from this much belief up ("may have Refresh (23%)"). */
export const MAY_CURE = 0.2;

/**
 * What their active Pokemon has that would lift the status a move of ours gives: {by, sure, p} or null.
 * cures  what WOULD lift it, by the simulator's rules (`rules.rs` `cured_by`: 'refresh', 'rest', 'naturalcure')
 * card   the decoder's card of that Pokemon: the moves it has shown, and what "Their sets" gives the ones it has not
 * own    its Natural Cure in the position's numbers ({sure, p}: known, or Smogon's share of the ability), if any
 * One is named: a certain one before a likely one, then the likelier; `p` is the figure as it was given, unchanged.
 */
export function cureOf(cures, card, own, holder = null) {
	const found = [];
	for (const by of cures || []) {
		if (by === 'naturalcure') {
			// (`of`: whose Smogon share `p` is: an ability's figure is usage, where a move's is the network's belief)
			if (own && (own.sure || own.p >= MAY_CURE)) found.push({ by, sure: !!own.sure, p: own.p, ...(holder && !own.sure ? { of: holder } : {}) });
		} else if (card?.seen.some((m) => m.id === by)) found.push({ by, sure: true, p: 1 });
		else {
			const p = guessOf(card, by);
			if (p >= MAY_CURE) found.push({ by, sure: false, p });
		}
	}
	return found.sort((a, b) => (b.sure - a.sure) || (b.p - a.p))[0] ?? null;
}

/** Counter or Mirror Coat their Pokemon has not shown is said from this much belief up ("may have Counter (23%)"). */
export const MAY_RETURN = 0.1;

/**
 * Whether their active Pokemon has the move that would turn a hit of ours back on us: {by, sure, p} or null.
 * by    the move that WOULD return it, by the simulator's rules (`rules.rs` `returned_by`: 'counter', 'mirrorcoat')
 * card  the decoder's card of that Pokemon: the moves it has shown, and what "Their sets" gives the ones it has not
 * `p` is that figure, as it was given, unchanged.
 */
export function backOf(by, card) {
	if (!by || !card) return null;
	if (card.seen.some((m) => m.id === by)) return { by, sure: true, p: 1 };
	const p = guessOf(card, by);
	return p >= MAY_RETURN ? { by, sure: false, p } : null;
}

/**
 * HOW OFTEN THE NETWORK'S SUREST CALLS ABOUT PEOPLE CAME TRUE. It learned from games against itself, and about people
 * it is surer than it is right: when its first expectation was one named switch at 90 % or more, the person made that
 * switch 185 times of 261 (71 %, 95 % interval 65 to 77); a named move at 90 % or more, 1,378 times of 1,852 (74 %, 71
 * to 77). A move at 95 % or more is no better a call: 342 of 444 (77 %, 73 to 81) against 1,036 of 1,408 at 90 to 95 %
 * (74 %, 70 to 77), so moves have one band. (Until 2026-12-30 this said 88.5 % at 95 % or more: 54 of 61 calls, three
 * September days.) Against its own past versions the same calls held about 9 in 10 (363 of 407 and 1,715 of 1,856).
 * Source, the one place these figures come from: `designs/research_state/measurements/assist_forecast_2026-12-30/`
 * (`calls.json`, set `pooled`, head `old`): the best model's own forecast head on rated public games of 2026-09-21 to
 * 23 and 2026-10-01 to 12-29, players rated 1500 or more, read from the public lines, over the turns whose choice was
 * seen. `right`: percent; `n`: how many such calls were counted.
 * The percentages on the panel are never rescaled by this: a plain note is put beside them, in a game against people.
 */
export const AGAINST_PEOPLE = {
	switch: [{ from: 0.9, to: Infinity, right: 70.9, n: 261 }],
	move: [{ from: 0.9, to: Infinity, right: 74.4, n: 1852 }],
};
/** The measured record of a call of this kind ('move' | 'switch') made with probability p, or null below 90 %. */
export function againstPeople(kind, p) {
	const bin = (AGAINST_PEOPLE[kind] || []).find((b) => p >= b.from && p < b.to);
	return bin ? { kind, right: bin.right, n: bin.n } : null;
}

/**
 * HOW OFTEN STRONG PLAYERS USE EXPLOSION OR SELF-DESTRUCT, a base rate that stands beside the move where the panel lists it.
 * It is not a forecast for the turn and touches none: the network's own figure for the move, the forecast's sum to 100 %,
 * the pick and the win estimate stay as they are.
 *   uses / turns: rated public games of 2026-05-18 to 12-25, the player at 1500 or more. `uses`: turns on which the move
 *   was really used. `turns`: turns with such a Pokemon in play, times the share of its species' sets that carry
 *   either move (Smogon's usage: whether an unseen set carries it is not known), so an estimate of the turns it was carried.
 *   byHp   the ten commonest carriers, by their HP at the start of the turn: 16,647 of 238,533 above 67 % (7.0 in 100),
 *          8,646 of 76,142 at 34 to 67 % (11.4), 4,693 of 39,390 below 34 % (11.9)
 *   others the 21 other species with a carrier share of 20 % or more, too few turns to split: 4,480 of 56,725 (7.9)
 * Source: `~/.cache/gen3ai/handoffs/explosion_2026-12-25/result_e1.json` (`beside.by_hp_band.*.people_1500_reading_a`,
 * `E1.people_1500_reading_a_all_others`), counted again from its daily files on 2026-12-30 with the same result.
 * That the forecast hardly ever expects it: over 4,311 public games it gave the move 0.02 of the uses that came (1,719;
 * `designs/research_state/measurements/assist_forecast_2026-12-30/result_test2.json`, people, `old_over_use`).
 * Baton Pass has no such line: no public count of the turns it was carried exists.
 */
export const EXPLODES = {
	byHp: [{ from: 68, hp: 'above 67%', uses: 16647, turns: 238533 }, { from: 34, hp: 'at 34–67%', uses: 8646, turns: 76142 }, { from: 0, hp: 'below 34%', uses: 4693, turns: 39390 }],
	ten: ['snorlax', 'metagross', 'forretress', 'gengar', 'claydol', 'cloyster', 'weezing', 'regirock', 'steelix', 'exeggutor'],
	others: { hp: null, uses: 4480, turns: 56725 },
	rest: ['golem', 'muk', 'haunter', 'onix', 'electrode', 'sudowoodo', 'qwilfish', 'magcargo', 'corsola', 'smeargle', 'shiftry', 'nosepass', 'swalot', 'wailord', 'camerupt', 'torkoal', 'solrock', 'glalie', 'metang', 'regice', 'registeel'],
};
const BOOM = ['explosion', 'selfdestruct'];
/**
 * The base rate for their active Pokemon: {ids, hp, uses, turns, per100} or null (a species that was not counted, or no
 * such move that could do anything this turn).
 * them   the Pokemon in the position's numbers (`id`, `hp_pct`: its bar, whole percents); moves: its moves into ours
 * ids    its moves the rate is about (it counts the two together: the panel says it once)
 */
export function explodes(them, moves = []) {
	const ids = moves.filter((m) => BOOM.includes(m.id) && !(m.cannot?.p >= 1) && !deadOn(m)?.all).map((m) => m.id);
	if (!them || !ids.length) return null;
	const row = EXPLODES.ten.includes(them.id) ? EXPLODES.byHp.find((b) => them.hp_pct >= b.from) : EXPLODES.rest.includes(them.id) ? EXPLODES.others : null;
	return row ? { ids, hp: row.hp, uses: row.uses, turns: row.turns, per100: Math.round((100 * row.uses) / row.turns) } : null;
}

/** Whether a move does nothing at all to the Pokemon it is aimed at (`numbers.js`, which words it too). */
export const deadOn = (m) => globalThis.Gen3Numbers.deadOn(m);

/**
 * pick     our legal actions with the network's probabilities, best first (`decode.js` `pick`)
 * intent   what it expects them to do (`decode.js` `intent`), or null when they have no choice
 * calc     the position's numbers (`board.rs` `position`), or null / {error}
 * mons     the decoder's cards of their revealed Pokemon
 * people   the opponent is a person (the public site), not one of our own bots: see `AGAINST_PEOPLE`
 * setFigure (card, move id) -> the ladder table's figure for that move on the set shown, or null where the table did not
 *          answer for that Pokemon (`setsource.js`); only for the "rare on this set" mark
 * -> {pick, intent, ours, theirs, usual}
 *    pick, intent   the same rows, each with what applies to it (below), the ones that can happen first
 *    ours, theirs   what holds that side in: {verdict, by, p, removed (the share of the switches taken out, when it is
 *                   certain), marked (the share of the switches that are marked, when it is not), request}, or null
 *    usual          how often strong players use the Explosion or Self-Destruct it may have (`explodes`), or null; no row is
 *                   changed by it
 * A row may carry:
 *    mark    {kind: 'trapped', verdict: 'likely' | 'possible', by, p}   a switch that their ability probably stops
 *            {kind: 'cannot', why, p}                                   a move that cannot be chosen this turn (p < 1: probably)
 *    dead    `deadOn` of the move into their active Pokemon (ours), into ours (theirs)
 *    swap    {id, to, p, total}: the switch of theirs the network expects most, when the pick does nothing to their
 *            active Pokemon or a switch is expected at all (`EXPECT_SWITCH`); the panel words what the pick does to it
 *    chance  Protect, Detect, Endure: the chance it works this turn, when that is less than certain
 *    endure  {shown, p, chance}: their active Pokemon has shown Endure or probably has it; what a KO figure must say
 *    cure    {by, sure, p, of?}: a move of ours that gives a status, and their active Pokemon can lift it again (`cureOf`):
 *            it has shown Refresh or Rest, has Natural Cure, or may have one of them (`MAY_CURE`). Never on a move
 *            that does nothing to it anyway (`dead.all`)
 *    back    {by, sure, p}: a move of ours that damages their active Pokemon, which has shown Counter or Mirror Coat,
 *            whichever returns that move, or may have it (`backOf`, `MAY_RETURN`). Never on a move that does nothing to
 *            it (`dead.all`), and never where the hit is a KO whatever set it has (it does not live to answer)
 *    unsure  the row may well not do what it says (drawn dashed on Showdown's buttons)
 *    people  (their FIRST expected action, named, at 90 % or more, against a person) how often such a call came true:
 *            `againstPeople`; the same on a pick's `swap` when it rests on such a switch
 *    rare    {p}: (a move of theirs they have not shown) the ladder table gives it under `RARE_ON_SET` on the set shown
 */
export function annotate({ pick, intent, calc, mons = [], people = false, setFigure = null }) {
	if (!pick) return { pick, intent, ours: null, theirs: null, usual: null };
	const foe = mons.find((m) => m.active && !m.fainted);
	// (a move they have not shown that the ladder table finds rare on this set: marked, never moved or changed)
	const rare = (r) => {
		const p = r.kind === 'move' && !r.seen && foe && setFigure ? setFigure(foe, r.id) : null;
		return typeof p === 'number' && p < RARE_ON_SET ? { ...r, rare: { p } } : r;
	};
	if (!calc || calc.error) return { pick, intent: intent && intent.map(rare), ours: null, theirs: null, usual: null };
	const mine = calc.out?.find((x) => x.active);            // our moves into their active Pokemon
	const hits = calc.in?.find((x) => x.active);             // theirs into ours
	const them = calc.them?.find((m) => m.active && !m.fainted);   // the same Pokemon in the position's numbers
	const switches = (intent || []).filter((r) => r.kind === 'switch' && r.id).sort((a, b) => b.p - a.p);
	const total = (intent || []).filter((r) => r.kind === 'switch' || r.kind === 'other_species').reduce((s, r) => s + r.p, 0);
	const endureP = foe?.seen.some((m) => m.id === 'endure') ? 1 : guessOf(foe, 'endure');
	// their first expected action, when it is one named move or switch and the opponent is a person
	const first = people && intent ? [...intent].sort((a, b) => b.p - a.p)[0] : null;
	const sure = first && first.id && (first.kind === 'move' || first.kind === 'switch') ? againstPeople(first.kind, first.p) : null;

	// WHAT MAY BE MOVED BELOW THE REST. Only what is CERTAIN: a move that cannot be chosen this turn by a fact (a Taunt,
	// an Encore, a Disable, a Choice Band that was shown). A reason that rests on a guess (a Choice Band their Pokemon
	// has not shown: Smogon's share of the item) marks the row and leaves it where the network put it. THEIR rows are
	// never moved on a guess of any kind: an Aerodactyl that has used Substitute would have its attacks
	// moved under "show more" because most Aerodactyl hold a Choice Band, and it may well use one of them.
	// The one exception is OURS and asked for: our switches that their ability probably stops stand below what can
	// happen (the mark says so with its share); the server may still refuse them.
	const barred = (r) => r.mark?.kind === 'cannot' && r.mark.p >= 1;
	const order = (rows, ours) => {
		const below = (r) => barred(r) || (ours && r.mark?.kind === 'trapped' && r.mark.verdict === 'likely');
		return [...rows.filter((r) => !below(r)), ...rows.filter(below)];
	};
	const held = (trap, rows, isSwitch) => {
		if (!trap) return [rows, null];
		if (trap.verdict !== 'certain') {
			// (`marked`: the share the network gave the switches that are marked; they may be folded away below the rows that can happen)
			return [rows.map((r) => (isSwitch(r) ? { ...r, unsure: true, mark: { kind: 'trapped', verdict: trap.verdict, by: trap.by, p: trap.p } } : r)),
				{ ...trap, removed: 0, marked: rows.filter(isSwitch).reduce((s, r) => s + r.p, 0) }];
		}
		return [rows.filter((r) => !isSwitch(r)), { ...trap, removed: rows.filter(isSwitch).reduce((s, r) => s + r.p, 0) }];
	};

	let ours = pick.map((r) => {
		if (r.kind !== 'move') return r;
		const m = mine?.moves.find((x) => sameMove(x.id, r.id));
		if (!m) return r;
		const o = { ...r };
		if (m.cannot) o.mark = { kind: 'cannot', why: m.cannot.why, p: m.cannot.p };
		const dead = deadOn(m);
		if (dead) o.dead = dead;
		if (switches[0] && (dead || total >= EXPECT_SWITCH)) {
			o.swap = { id: switches[0].id, to: switches[0].label.replace(/^Switch to /, ''), p: switches[0].p, total };
			if (sure && first === switches[0]) o.swap.people = sure;
		}
		const cure = dead?.all ? null : cureOf(m.cures, foe, them?.natural_cure, them?.species || foe?.species || null);
		if (cure) o.cure = cure;
		// (a KO for every set it may have: `range` is over the likely sets, `ko` the one shown when there is no range)
		const kills = (m.range ? m.range.ko_one[0] : m.ko?.one ?? 0) >= 1;
		const back = dead?.all || kills ? null : backOf(m.back, foe);
		if (back) o.back = back;
		if (m.chance !== undefined && m.chance < 1) o.chance = m.chance;
		if (endureP >= PROBABLY_HAS && ((m.ko?.one ?? 0) > 0 || (m.range?.ko_one[1] ?? 0) > 0)) o.endure = { shown: endureP >= 1, p: endureP, chance: calc.protect?.theirs?.chance ?? 1 };
		if (o.mark || dead?.all || (dead && dead.fails * 2 >= dead.sets) || (o.chance ?? 1) <= 0.5) o.unsure = true;
		return o;
	});
	let trapOurs;
	[ours, trapOurs] = held(calc.trap?.ours, ours, (r) => r.kind === 'switch');

	let theirs = intent && intent.map((r0) => {
		const r = rare(sure && r0 === first ? { ...r0, people: sure } : r0);
		if (r.kind !== 'move') return r;
		const m = hits?.moves.find((x) => sameMove(x.id, r.id));
		if (!m) return r;
		const o = { ...r };
		if (m.cannot) o.mark = { kind: 'cannot', why: m.cannot.why, p: m.cannot.p };
		const dead = deadOn(m);
		if (dead) o.dead = dead;
		if (m.chance !== undefined && m.chance < 1) o.chance = m.chance;
		return o;
	});
	let trapTheirs = null;
	if (theirs) [theirs, trapTheirs] = held(calc.trap?.theirs, theirs, (r) => r.kind === 'switch' || r.kind === 'other_species');
	return { pick: order(ours, true), intent: theirs && order(theirs, false), ours: trapOurs, theirs: trapTheirs, usual: intent ? explodes(them, hits?.moves) : null };
}
