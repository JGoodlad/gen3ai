// "You versus the model": before the model's prediction is shown, the player picks what they expect the opponent to do.
// Both are scored on the same short list of options, against what the opponent then did (the reader's own label of
// their choice, the one the network is trained on). A turn with no choice of theirs to score is not counted.
import { moveKey, toID } from './team.js';

/** The options for a decision: their shown moves, the species' most used moves (Smogon usage, not the model), the
 *  Pokemon they have shown, and two catch-alls. Nothing here comes from the network. */
export function guessOptions(decoder, slots) {
	const act = slots.find((s) => s.known && s.active && s.hp > 0);
	if (!act) return [];
	const hp = (id) => (id.startsWith('hiddenpower') ? 'hiddenpower' : id);
	const seen = act.seen.map((n) => hp(moveKey(decoder.moveId(n))));
	const usual = seen.length >= 4 ? [] : (decoder.t.usage_moves[act.id] || []).filter((m) => !seen.includes(m)).slice(0, 8 - seen.length);
	const opts = [
		...seen.map((id) => ({ key: `m:${id}`, label: decoder.moveName(id), seen: true })),
		...usual.map((id) => ({ key: `m:${id}`, label: decoder.moveName(id), seen: false })),
	];
	if (seen.length < 4) opts.push({ key: 'm:*', label: 'Another move', seen: false });
	for (const s of slots) if (s.known && !s.active && s.hp > 0) opts.push({ key: `s:${s.id}`, label: `Switch to ${s.species}`, seen: true });
	if (slots.some((s) => !s.known)) opts.push({ key: 's:*', label: 'Switch to an unseen Pokémon', seen: false });
	return opts;
}

/** The model's probabilities on the player's options. */
export function modelOnOptions(options, intent) {
	const keys = new Set(options.map((o) => o.key));
	const p = Object.fromEntries(options.map((o) => [o.key, 0]));
	const put = (key, any, q) => {
		const k = keys.has(key) ? key : any;
		if (k in p) p[k] += q;
	};
	for (const r of intent) {
		if (r.kind === 'move') put(`m:${r.id.startsWith('hiddenpower') ? 'hiddenpower' : r.id}`, 'm:*', r.p);
		else if (r.kind === 'other_move') put('m:*', 'm:*', r.p);
		else if (r.kind === 'switch') put(`s:${r.id}`, 's:*', r.p);
		else put('s:*', 's:*', r.p);
	}
	return p;
}

/** The option the opponent's choice falls in, or null when they made none (a forced replacement, asleep, ...). */
export function actualKey(options, label) {
	if (!label) return null;
	const keys = new Set(options.map((o) => o.key));
	if (label.kind === 0 && label.move_id) {
		const id = moveKey(label.move_id);
		const k = `m:${id.startsWith('hiddenpower') ? 'hiddenpower' : id}`;
		return keys.has(k) ? k : (keys.has('m:*') ? 'm:*' : null);
	}
	if (label.kind === 1 && label.switch_species) {
		const k = `s:${toID(label.switch_species)}`;
		return keys.has(k) ? k : (keys.has('s:*') ? 's:*' : null);
	}
	return null;
}

/**
 * Our side of the turn before: what our first pick was and what the player then chose.
 * mine   {id, top: {token, label, p}, labels: {token: label}}: the picks shown at that decision (null: none were)
 * chose  {id, token, text}: the choice the page sent for it (null: none was seen)
 * -> {pick, pickP, chose, same, inferred, refused}, or null when no pick was shown. `same` only says the two were the same choice.
 */
export function ourSide(mine, chose) {
	if (!mine?.top) return null;
	const made = chose && chose.id === mine.id && chose.token ? chose : null;
	// `inferred`: the click itself was not seen, and the choice is read from what the battle then showed.
	// `refused`: the server turned the choice down (a switch out of a trap), and it sent the request again
	return { pick: mine.top.label, pickP: mine.top.p, chose: made ? (mine.labels[made.token] ?? made.text ?? made.token) : null, same: !!made && made.token === mine.top.token,
		inferred: !!made?.inferred, refused: !!made?.refused };
}

export const topKey = (p) => Object.entries(p).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;

/**
 * Where a scored turn was played: 'public' | 'demo' | 'local' | 'other' (the saved games' `head.where`). A record from before the
 * field existed says only its socket's host: the public site's are play.pokemonshowdown.com and *.psim.us, and every
 * other one (the box's address, localhost) was a server of ours.
 */
export function playedOn(rec) {
	if (['public', 'demo', 'local', 'other'].includes(rec.where)) return rec.where;
	const host = String(rec.battle ?? '').split('/')[0].toLowerCase();
	return host === 'play.pokemonshowdown.com' || host.endsWith('.psim.us') ? 'public' : 'local';
}

/**
 * The all-time record is of the public server only: a demo game must not count in it.
 * keys, records: the stored records and their keys, in the same order -> {keep: the public ones, drop: the keys of the rest}.
 */
export function publicOnly(keys, records) {
	const out = { keep: [], drop: [] };
	records.forEach((r, i) => (playedOn(r) === 'public' ? out.keep.push(r) : out.drop.push(keys[i])));
	return out;
}

export function tally(records) {
	const t = { turns: records.length, model: 0, guessed: 0, you: 0, modelOnGuessed: 0 };
	for (const r of records) {
		const m = r.model_top === r.actual;
		t.model += m;
		if (r.guess) {
			t.guessed++;
			t.you += r.guess === r.actual;
			t.modelOnGuessed += m;
		}
	}
	return t;
}
