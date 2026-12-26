// The network's arrays, in words. Same tables and same rules as the prober's views (`main/prober/engine/readout.py`,
// `scouting.py`); `decode_oracle_test.py` holds the two equal on recorded decisions.
import { moveKey, toID } from './team.js';

/** The wire form of the arrays (box) -> typed arrays. */
export function decodeArrays(outputs) {
	const out = {};
	for (const [k, v] of Object.entries(outputs)) {
		const bin = atob(v.b64);
		const bytes = new Uint8Array(bin.length);
		for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
		out[k] = v.dtype === 'f4' ? new Float32Array(bytes.buffer) : new Int32Array(bytes.buffer);
	}
	return out;
}

const HP = 237;   // the untyped Hidden Power's move number
/** A Hidden Power type the network gives at least this much is one the damage numbers must cover. */
export const HP_TYPE_FLOOR = 0.03;
/** A Pokemon's guessed moves: the ones not shown with at least this much, at most `GUESS_MAX` of them, the likeliest
 *  first. The same rule for the network's belief here and for the ladder set table's answer (`setsource.js`). */
export const GUESS_FLOOR = 0.1;
export const GUESS_MAX = 6;

export class Decoder {
	constructor(tables) {
		this.t = tables;
	}
	species(num) { return (this.t.species[num] || ['', `species #${num}`])[1]; }
	speciesId(num) { return (this.t.species[num] || [''])[0]; }
	speciesName(id) {
		this.byId ??= Object.fromEntries(Object.values(this.t.species));
		return this.byId[id] || id;
	}
	move(num) { return (this.t.moves[num] || ['', `move #${num}`])[1]; }
	moveId(num) { return (this.t.moves[num] || [''])[0]; }
	moveName(id) {
		this.moveById ??= Object.fromEntries(Object.values(this.t.moves));
		return this.moveById[id] || id;
	}
	item(num) { return (this.t.items[num] || ['', `item #${num}`])[1]; }

	/** What the observation says about their six slots: revealed species, moves shown, item shown. */
	oppSlots(row) {
		const L = this.t.layout;
		return Array.from({ length: 6 }, (_, j) => {
			const b = L.opp_team + j * L.mon;
			if (row[b + L.species_known] <= 0.5) return { slot: j, known: false };
			const seen = [];
			for (let k = 0; k < 4; k++) {
				const m = b + L.moves + k * L.move_slot;
				if (row[m + L.move_known] > 0.5) seen.push(Math.trunc(row[m]));
			}
			const id = Math.trunc(row[b]);
			return {
				slot: j, known: true, num: id, id: this.speciesId(id), species: this.species(id), active: row[b + L.active] > 0.5,
				hp: row[b + L.hp], seen,
				item: row[b + L.item + 1] >= 0.5 ? { num: Math.trunc(row[b + L.item]), used: row[b + L.item + 2] >= 0.5 } : null,
			};
		});
	}

	/** Every candidate for what they choose this turn, most likely first. */
	intent(out) {
		const F = out.intent_p.length;
		const K = F - 8;
		const rows = [];
		for (let c = 0; c < F; c++) {
			if (!out.intent_live[c]) continue;
			const num = out.intent_cand[c];
			const p = out.intent_p[c];
			if (c < K) rows.push({ kind: 'move', id: this.moveId(num), label: this.move(num), seen: !!out.seat_revealed[c], p });
			else if (c === K) rows.push({ kind: 'other_move', id: '', label: 'Any other move', seen: false, p });
			else if (c < F - 1) {
				const j = c - K - 1;
				const hyp = !!out.slot_is_hyp[j];
				rows.push({ kind: 'switch', id: this.speciesId(num), label: `Switch to ${this.species(num)}`, seen: !hyp,
					presence: hyp ? out.slot_pi[j] : null, p });
			} else rows.push({ kind: 'other_species', id: '', label: 'Switch to another unseen one', seen: false, p });
		}
		return rows.sort((a, b) => b.p - a.p);
	}

	/** The unseen part of their team: the chance each species is on it. */
	expectedTeam(out, slots, top = 10) {
		const hidden = slots.filter((s) => !s.known).length;
		if (!hidden) return { hidden: 0, rows: [], rest: 0 };
		const all = Array.from(out.species_pi, (p, num) => ({ num, p })).filter((r) => r.p > 0).sort((a, b) => b.p - a.p || a.num - b.num);
		const rows = all.slice(0, top).map(({ num, p }) => ({ id: this.speciesId(num), species: this.species(num), p }));
		return { hidden, rows, rest: all.slice(top).reduce((s, r) => s + r.p, 0) };
	}

	/** Slot j's move beliefs: [{num, id, name, p, types}], Hidden Power's sixteen types as one entry. */
	moveBelief(out, j) {
		const M = out.move_p.length / 6;
		const p = Array.from(out.move_p.subarray(j * M, (j + 1) * M));
		const typed = this.t.hp_nums.map((n) => p[n]);
		const sum = typed.reduce((a, b) => a + b, 0);
		for (const n of this.t.hp_nums) p[n] = 0;
		p[HP] = Math.min(1, sum);
		return p.map((q, num) => ({ num, id: this.moveId(num), name: this.move(num), p: q,
			types: num === HP ? typed.map((q2, i) => ({ type: this.t.hp_types[i], p: sum > 0 ? q2 / sum : 0 })).sort((a, b) => b.p - a.p) : null }))
			.sort((a, b) => b.p - a.p || a.num - b.num);
	}

	top(arr, j, n) {
		const W = arr.length / 6;
		return Array.from(arr.subarray(j * W, (j + 1) * W), (p, num) => ({ num, p })).sort((a, b) => b.p - a.p || a.num - b.num).slice(0, n);
	}

	/** One card per revealed Pokemon: what it showed, and what the network guesses for the rest. `guesses` is always the
	 *  network's belief; what the panel shows is decided in one place, `numbers.js` `believed` (the core may put the
	 *  ladder set table's answer beside it, as `setSource`). */
	mons(out, slots) {
		const cards = slots.filter((s) => s.known).map((s) => {
			const seenKeys = new Set(s.seen.map((n) => (this.t.hp_nums.includes(n) ? HP : n)));
			const belief = this.moveBelief(out, s.slot);
			const hpRow = belief.find((m) => m.num === HP);
			const label = (m) => (m.num === HP && m.types[0].p >= 0.5 ? `Hidden Power ${m.types[0].type}` : m.name);
			const seen = s.seen.map((n) => ({ id: moveKey(this.moveId(n)), name: n === HP && hpRow.types[0].p >= 0.5
				? `Hidden Power (${hpRow.types[0].type}?)` : this.move(n) }));
			const hpType = hpRow.types[0].p >= 0.5 ? hpRow.types[0].type : null;
			// every type the network gives its Hidden Power a real chance of (the type is never shown in gen 3)
			const hpTypes = hpRow.types.filter((t) => t.p >= HP_TYPE_FLOOR).map((t) => ({ type: t.type, p: t.p }));
			const open = 4 - seen.length;
			const guesses = open > 0 ? belief.filter((m) => !seenKeys.has(m.num) && m.p >= GUESS_FLOOR).slice(0, GUESS_MAX)
				.map((m) => ({ id: m.id, name: label(m), p: m.p })) : [];
			const [atk, def, spa, spd, spe] = out.spread.subarray(s.slot * 5, s.slot * 5 + 5);
			return {
				slot: s.slot, id: s.id, species: s.species, active: s.active, fainted: s.hp <= 0, seen, open, guesses, hpType, hpTypes,
				item: s.item ? { seen: true, name: this.item(s.item.num), used: s.item.used }
					: { seen: false, guesses: this.top(out.item_p, s.slot, 3).map((r) => ({ id: (this.t.items[r.num] || [])[0], name: this.item(r.num), p: r.p })) },
				nature: this.top(out.nature_p, s.slot, 2).map((r) => ({ name: this.t.natures[r.num] || `#${r.num}`, p: r.p })),
				stats: { atk, def, spa, spd, spe }, range: this.t.stat_range[s.id] || null,
			};
		});
		return cards.sort((a, b) => (b.active - a.active) || (a.fainted - b.fainted) || (a.slot - b.slot));
	}

	/** Our legal actions with the network's probabilities, best first. `request` names them. */
	pick(out, frame, request) {
		const moves = request?.active?.[0]?.moves || [];
		const mons = request?.side?.pokemon || [];
		const rows = Object.entries(frame.tokens).filter(([i]) => frame.mask[i] === 1).map(([i, token]) => {
			const idx = Number(i);
			let label;
			let id = null;
			let nick = null;
			if (idx < 6) {
				nick = token.slice('switch '.length);
				const mon = mons.find((m) => m.ident.replace(/^p[12][a-c]?: /, '') === nick);
				const sp = mon ? mon.details.split(',')[0] : nick;
				label = `Switch to ${sp}${toID(sp) !== toID(nick) ? ` (${nick})` : ''}`;
			} else if (idx < 10) {
				// the request names a Hidden Power with its power ("Hidden Power Ice 70"); everywhere else it is "Hidden Power Ice"
				label = (moves[idx - 6]?.move || token.replace(/^move /, '')).replace(/^(Hidden Power .*?) \d+$/, '$1');
				id = moveKey(moves[idx - 6]?.id || token.replace(/^move /, ''));
			} else {
				label = 'Struggle';
				id = 'struggle';
			}
			return { idx, token, label, id, nick, kind: idx < 6 ? 'switch' : 'move', p: Math.exp(out.logp[idx]) };
		});
		return rows.sort((a, b) => b.p - a.p || a.idx - b.idx);
	}
}
