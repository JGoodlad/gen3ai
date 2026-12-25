// Which team is the player using? The reader needs the EVs, IVs and nature, which only the client's own `/utm` holds.
// A team the page sent is used for a battle only when the server's first request agrees with it: every Pokemon, every
// stat and every move. No match means no advice, never a guess.
export const toID = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '');
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];

export function parsePacked(packed) {
	return String(packed).split(']').filter(Boolean).map((mon) => {
		const f = mon.split('|');
		if (f.length !== 12) throw new Error(`a packed Pokemon with ${f.length} fields`);
		const list = (s, dflt, one) => {
			if (s === '') return Array(6).fill(one);
			const v = s.split(',');
			return STATS.map((_, i) => (v[i] === undefined || v[i] === '' ? dflt : Number(v[i])));
		};
		return {
			name: f[0], species: f[1] || f[0], item: toID(f[2]), ability: f[3], moves: f[4].split(',').map(toID).filter(Boolean),
			nature: toID(f[5]) || 'serious', evs: list(f[6], 0, 0), gender: f[7], ivs: list(f[8], 31, 31),
			shiny: f[9], level: f[10] ? Number(f[10]) : 100, rest: f[11],
		};
	});
}

export function pack(team) {
	return team.map((m) => [m.name, toID(m.species) === toID(m.name) ? '' : m.species, m.item, m.ability, m.moves.join(','),
		m.nature, m.evs.join(','), m.gender, m.ivs.join(','), m.shiny, m.level === 100 ? '' : m.level, m.rest].join('|')).join(']');
}

export function calcStats(tables, speciesId, level, evs, ivs, nature) {
	const base = tables.base_stats[speciesId];
	const mult = tables.nature_mult[nature];
	if (!base || !mult) return null;
	const core = (i) => Math.floor(((2 * base[i] + ivs[i] + Math.floor(evs[i] / 4)) * level) / 100);
	const out = { hp: speciesId === 'shedinja' ? 1 : core(0) + level + 10 };
	STATS.slice(1).forEach((s, k) => {
		const x = core(k + 1) + 5;
		// gen 3 multiplies by 110 / 100 or 90 / 100 in integers
		out[s] = Math.floor((x * Math.round((mult[s] ?? 1) * 100)) / 100);
	});
	return out;
}

// `hiddenpowerice70` / `return102` -> the move's id without its base power
export const moveKey = (id) => {
	const k = toID(id);
	return /^(hiddenpower|return|frustration)/.test(k) ? k.replace(/\d+$/, '') : k;
};

function requestMons(request) {
	return request.side.pokemon.map((p) => ({
		species: toID(p.details.split(',')[0]),
		level: Number((/, L(\d+)/.exec(p.details) || [0, 100])[1]),
		hp: Number((/\/(\d+)/.exec(p.condition) || [0, 0])[1]),
		stats: p.stats, moves: p.moves.map(moveKey).sort(),
	}));
}

const sameMoves = (sent, req) => sent.length === req.length && req.every((m, i) => m === sent[i] ||
	(m.startsWith('hiddenpower') && sent[i] === 'hiddenpower'));

/** The canonical packed team when `packed` is the team this request shows, else null. */
export function matchTeam(tables, packed, request) {
	let team;
	try {
		team = parsePacked(packed);
	} catch {
		return null;
	}
	const mons = requestMons(request);
	if (team.length !== mons.length) return null;
	const left = team.slice();
	for (const want of mons) {
		const at = left.findIndex((m) => {
			if (toID(m.species) !== want.species || m.level !== want.level) return false;
			if (!sameMoves(m.moves.map(moveKey).sort(), want.moves)) return false;
			const typed = m.moves.map(moveKey).find((x) => x.startsWith('hiddenpower') && x.length > 11);
			const options = [m.ivs];
			// the server fills in a typed Hidden Power's IVs when the team left them all at 31
			if (typed && m.ivs.every((x) => x === 31)) {
				options.push(tables.hp_ivs[typed.slice(11)] || m.ivs);
			}
			for (const ivs of options) {
				const st = calcStats(tables, want.species, m.level, m.evs, ivs, m.nature);
				if (st && st.hp === want.hp && STATS.slice(1).every((s) => st[s] === want.stats[s])) {
					m.ivs = ivs;
					return true;
				}
			}
			return false;
		});
		if (at < 0) return null;
		left.splice(at, 1);
	}
	return pack(team);
}
