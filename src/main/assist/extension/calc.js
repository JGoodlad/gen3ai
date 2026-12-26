// The damage and speed numbers beside the network's read.
//
// The arithmetic is not here: it is the simulator's own damage code inside `vendor/reader.wasm` (`reader_wasm/src/calc.rs`,
// held equal to Showdown's by `e2e/calc_fuzz.mjs`). The battle state behind every number is a reading of the messages this
// page received, by the same reader, in an instance of its own: a failure there costs the numbers, never the advice,
// and never halts anything. This file decides one thing: which sets to ASSUME for what the opponent has not shown.
//
// Sets come from Smogon's usage statistics (`vendor/sets.json`), never from our own teams. The default spread is the
// one most consistent with the network's belief about the Pokemon's stats; the range is over every spread, item and
// ability listed.
import { calcStats } from './team.js';
import './numbers.js';

const STATS = ['atk', 'def', 'spa', 'spd', 'spe'];
const FLAT = { spreads: [['Hardy', [84, 84, 84, 84, 84, 84], 0]], items: [], abilities: [], none: true };
/** A move the network gives at least this much is answered as "likely". */
export const LIKELY_MOVE = 0.1;
export const LIKELY_ITEM = 0.1;

/** How far a spread's stat may sit from the network's believed one before it counts against it: one "sigma", relative.
 *  Wide on purpose. The network's five numbers are an average over the spreads it finds possible, not one spread, so a
 *  rare spread that happens to sit near that average must not beat a common one: at 0.12 a nature's 10% is under one
 *  sigma, and only a clear disagreement (252 Speed EVs against none is about 3) outweighs Smogon's usage. */
const BELIEF_SIGMA = 0.12;

/** The least the network's nature belief counts for a nature it does not list (it lists its two likeliest). */
const NATURE_FLOOR = 0.02;

/**
 * The Smogon spread most consistent with the network's belief: how often the spread is used (Smogon's weight), times
 * the network's probability for its nature, times how well its five stats fit the five the network believes. The
 * network says nothing about HP, so between spreads that fit equally, usage decides.
 * natures: [{name, p}], the network's likeliest natures (absent: the nature is not weighed).
 */
export function likeliestSpread(tables, speciesId, spreads, belief, natures = null) {
	let best = 0;
	let bestScore = -Infinity;
	spreads.forEach(([nature, evs, w], i) => {
		const st = calcStats(tables, speciesId, 100, evs, [31, 31, 31, 31, 31, 31], nature.toLowerCase());
		if (!st) return;
		const misfit = STATS.reduce((sum, k) => sum + ((st[k] - belief[k]) / (BELIEF_SIGMA * Math.max(1, belief[k]))) ** 2, 0);
		const believed = natures ? Math.max(NATURE_FLOOR, natures.find((n) => n.name.toLowerCase() === nature.toLowerCase())?.p ?? 0) : 1;
		const score = Math.log(Math.max(w, 1e-4)) + Math.log(believed) - misfit / 2;
		if (score > bestScore + 1e-12) {
			best = i;
			bestScore = score;
		}
	});
	return best;
}

/**
 * What to assume about one opposing Pokemon.
 * card   the decoder's card for it (`decode.js` `mons`): the network's belief
 * edit   what the player set by hand: {nature, evs, item, ability}, each optional
 * -> {question: the set as `reader_wasm/src/board.rs` reads it, shown: what the panel says about it}
 */
export function assume(tables, sets, card, edit = {}) {
	const known = sets?.species?.[card.id] || FLAT;
	const all = known.spreads.map(([nature, evs, w]) => ({ nature, evs, w }));
	let spreads;
	let spreadSrc = 'assumed';
	if (edit.nature || edit.evs) {
		const base = all[likeliestSpread(tables, card.id, known.spreads, card.stats, card.nature)];
		spreads = [{ nature: edit.nature || base.nature, evs: edit.evs || base.evs, w: 1 }];
		spreadSrc = 'edited';
	} else {
		const at = likeliestSpread(tables, card.id, known.spreads, card.stats, card.nature);
		spreads = [all[at], ...all.filter((_, i) => i !== at)];
	}
	// items: the one shown; else the player's; else the network's first guess, then its other likely ones and Smogon's
	let items;
	let itemSrc = 'assumed';
	if (edit.item !== undefined) {
		items = [edit.item];
		itemSrc = 'edited';
	} else if (card.item.seen) items = [];           // the reading knows it: `board.rs` takes it from there
	else {
		const net = card.item.guesses.filter((g, i) => g.id !== undefined && (i === 0 || g.p >= LIKELY_ITEM)).map((g) => g.id);
		const usual = known.items.filter(([, , p]) => p >= LIKELY_ITEM).map(([id]) => id);
		items = [...new Set([...net, ...usual])].slice(0, 4);
		if (!items.length) items = [''];
	}
	let abilities = known.abilities.map(([id]) => id);
	// Smogon's share of each ability, and of a Choice Band: what "likely trapped" and "locked into a move" are stated with
	let abilityP = known.abilities.map(([, , p]) => p);
	let band = known.items.find(([id]) => id === 'choiceband')?.[2] ?? 0;
	let abilitySrc = 'assumed';
	if (edit.ability !== undefined) {
		abilities = [edit.ability];
		abilityP = [1];
		abilitySrc = 'edited';
	}
	if (edit.item !== undefined) band = edit.item === 'choiceband' ? 1 : 0;
	return {
		question: { spreads, items, abilities, ability_p: abilityP, choice_band: band, src: { spread: spreadSrc, item: itemSrc, ability: abilitySrc } },
		shown: { weight: spreads[0].w, listed: known.none ? 0 : all.length, noData: !!known.none },
	};
}

const HP_TYPES = ['Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel', 'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark'];
/** Moves that are answered for whenever the species is known to run them at all: one use can end the Pokemon it hits. */
const ALWAYS = ['explosion', 'selfdestruct'];

/**
 * The moves of theirs to answer for beyond the ones shown: every move "Their sets" gives a tenth or more (`numbers.js`
 * `believed`: the ladder set table's figure where it applies, else the network's), the ones the network names as
 * candidates for this turn (`extra`), and Explosion / Self-Destruct when Smogon lists them for the species. A number
 * costs nothing to work out; a dangerous move with no number does.
 */
export function likelyMoves(card, extra = [], usual = []) {
	const bare = (id) => (id.startsWith('hiddenpower') ? 'hiddenpower' : id);
	const out = [...globalThis.Gen3Numbers.believed(card).guesses.filter((g) => g.p >= LIKELY_MOVE).map((g) => g.id), ...extra, ...(card.open > 0 ? usual.filter((id) => ALWAYS.includes(id)) : [])].map(bare);
	return [...new Set(out)].filter((id) => id && !card.seen.some((m) => bare(m.id) === id));
}

/** The types their Hidden Power may have, with the network's probability for each: every one it gives a real chance,
 *  or all sixteen when it says nothing. The type is never shown, so a believed type is never taken as the type. */
export function hiddenPowerTypes(card) {
	const types = card.hpTypes?.length ? card.hpTypes : HP_TYPES.map((type) => ({ type, p: 1 / HP_TYPES.length }));
	return types.map((t) => [t.type.toLowerCase(), t.p]);
}

export class Calc {
	/** open: async (q, ops) => a reader with `.calc(question)` (the WebAssembly one), or null when this add-on has none. */
	constructor(tables, open, loadSets) {
		Object.assign(this, { tables, open, loadSets });
		this.readers = new Map();        // battle key -> {reader, applied, asked} | {dead}
		this.sets = null;
	}

	/** This battle's own reading, brought up to the operations the session holds. */
	async reader(key, session) {
		let r = this.readers.get(key);
		if (r?.dead) throw new Error(r.dead);
		const ops = session.ops;
		// a session that was rebuilt from a shorter list (it never is today) would not be a continuation: start again
		if (!r || r.applied > ops.length) {
			const asked = r?.asked || null;
			if (r) this.close(key);
			r = { reader: await this.open({ room: session.room, side: session.side, name: session.name, team: session.team }, []), applied: 0, asked };
			this.readers.set(key, r);
		}
		// each write goes in with the sets last assumed, so that the damage a Substitute took can be worked out as it happens
		for (; r.applied < ops.length; r.applied++) {
			const op = ops[r.applied];
			if (op.c !== undefined) await r.reader.choose(op.c);
			else await r.reader.feedCalc(op.w, r.asked);
		}
		return r.reader;
	}

	close(key) {
		const r = this.readers.get(key);
		this.readers.delete(key);
		if (r?.reader) Promise.resolve(r.reader.close()).catch(() => {});
	}

	/**
	 * The numbers for the open decision. `cards`: the decoder's cards of their revealed Pokemon; `edits`: species id ->
	 * what the player set; `expected`: the ids of the moves the network expects of their active Pokemon this turn.
	 * Never throws: `{error}` says why there are no numbers.
	 */
	async position(key, session, cards, edits = {}, expected = []) {
		if (!this.open) return { error: 'This copy of the add-on was packed without the damage calculation.' };
		try {
			this.sets ??= await this.loadSets();
			const question = { sets: {}, moves: {}, hp_types: {} };
			const shown = {};
			for (const c of cards) {
				const a = assume(this.tables, this.sets, c, edits[c.id]);
				question.sets[c.id] = a.question;
				shown[c.id] = a.shown;
				// (`expected`: the moves the network names as candidates for this turn, which are their active Pokemon's)
				question.moves[c.id] = likelyMoves(c, c.active ? expected : [], this.tables.usage_moves[c.id] || []);
				question.hp_types[c.id] = hiddenPowerTypes(c);
			}
			const reader = await this.reader(key, session);
			this.readers.get(key).asked = question;
			const t = performance.now();
			const r = await reader.calc(question);
			if (r.error) return { error: `No damage numbers this turn: ${r.error}` };
			for (const m of r.them) Object.assign(m, { assumed: shown[m.id] });
			return { ...r, ms: Math.round((performance.now() - t) * 10) / 10 };
		} catch (e) {
			// the calculation's own reading failed: the numbers stop for this battle, and nothing else does
			this.close(key);
			this.readers.set(key, { dead: e.message });
			return { error: `No damage numbers in this battle: ${e.message}` };
		}
	}
}
